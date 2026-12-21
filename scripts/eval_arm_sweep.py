#!/usr/bin/env python3
"""Paired, inference-only evaluation of the guided 5194-D actor on spread4e.

Run baseline vs sweep, or sweep vs guard, in separate processes. Sample one
120-second task per environment, reusing pushes and rejecting mismatched starts.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
NAV_DT, STEPS = .2, 600
CHOICES = ('policy', 'slow_1', 'slow_2', 'brake', 'left', 'right')
DEFAULT_PAIR = ('baseline', 'sweep')
GUARD_PAIR = ('sweep', 'guard')


def make_pushes(seed, n):
    """Fixed world XY velocity increments, with stage-1 interval and amplitude."""
    rng = np.random.default_rng(seed)
    schedule = np.zeros((STEPS, n, 2), dtype=np.float32)
    for env_id in range(n):
        step = 0
        while True:
            step += math.ceil(rng.uniform(.2, 5.) / NAV_DT)
            if step > STEPS:
                break
            schedule[step - 1, env_id] = rng.uniform(-.5, .5, size=2)
    return schedule


def check_pairs(baseline, sweep):
    if set(baseline) != set(sweep):
        raise ValueError('Paired scene metadata fields differ.')
    for key in baseline:
        a, b = baseline[key], sweep[key]
        if a.shape != b.shape or not np.allclose(a, b, rtol=0, atol=1e-5, equal_nan=False):
            raise ValueError(f'Mismatched {key}; refusing unpaired evaluation.')


def read_first(path, n):
    rows = {}
    with path.open(encoding='utf-8') as stream:
        for line in stream:
            row = json.loads(line)
            i = row['env_id']
            if row['episode_index'] != 0 or i in rows or not 0 <= i < n:
                raise ValueError(f'Unexpected or duplicate episode {i} in {path}')
            rows[i] = row
    if len(rows) != n:
        raise ValueError(f'Incomplete evaluation: {len(rows)}/{n} episodes in {path}')
    return [rows[i] for i in range(n)]


def _mean(values):
    return sum(values) / len(values) if values else None


def episode_summary(rows):
    outcomes = Counter(row['outcome'] for row in rows)
    events = [row['arm_event'] for row in rows if row['upper_contact']]
    pre = [e['pre_contact'][0] for e in events if e['pre_contact']]
    return dict(episodes=len(rows), outcomes=dict(outcomes),
                success_rate=outcomes['success'] / len(rows), collision_rate=outcomes['collision'] / len(rows),
                timeout_rate=outcomes['timeout'] / len(rows), upper_contact_rate=len(events) / len(rows),
                arrival_s=_mean([r['duration_s'] for r in rows if r['outcome'] == 'success']),
                first_side=dict(Counter(e['first_side'] for e in events)),
                first_segment=dict(Counter(e['first_segment'] for e in events)),
                pre_contact_samples=len(pre),
                pre_vx_mps=_mean([p['vx_mps'] for p in pre if p['vx_mps'] is not None]),
                pre_abs_vy_mps=_mean([abs(p['vy_mps']) for p in pre if p['vy_mps'] is not None]),
                pre_abs_wz_radps=_mean([abs(p['wz_radps']) for p in pre if p['wz_radps'] is not None]),
                pre_sim_clearance_m=_mean([p['sim_arm_clearance_m'] for p in pre if p['sim_arm_clearance_m'] is not None]))


def paired_summary(baseline, sweep, *, labels=DEFAULT_PAIR):
    control, treatment = labels
    if not baseline or len(baseline) != len(sweep) or any(a['env_id'] != b['env_id'] for a, b in zip(baseline, sweep)):
        raise ValueError('Expected complete matching episode IDs.')
    def changed(key):
        def hits(row):
            return row['upper_contact'] if key == 'upper_contact' else row['outcome'] == key
        only_base, only_new = [], []
        for a, b in zip(baseline, sweep):
            if hits(a) != hits(b):
                (only_base if hits(a) else only_new).append(a['env_id'])
        # Exact two-sided McNemar test on discordant pairs only.
        m, k = len(only_base) + len(only_new), min(len(only_base), len(only_new))
        p = min(1., 2 * sum(math.comb(m, j) for j in range(k + 1)) / (1 << m))
        return {f'{control}_only': len(only_base), f'{treatment}_only': len(only_new),
                'delta_pp': 100 * (len(only_new) - len(only_base)) / len(baseline), 'exact_p': p,
                f'{control}_only_env_ids': only_base, f'{treatment}_only_env_ids': only_new}
    arrivals = [b['duration_s'] - a['duration_s'] for a, b in zip(baseline, sweep)
                if a['outcome'] == b['outcome'] == 'success']
    return {control: episode_summary(baseline), treatment: episode_summary(sweep),
            'paired': {key: changed(key) for key in ('upper_contact', 'success', 'timeout', 'collision')},
            'both_arrived': len(arrivals), 'mean_arrival_delta_s_both_arrived': _mean(arrivals)}


def fixed_push(env, env_ids, velocity_range):
    """Interval event at the same point as Isaac Lab push_by_setting_velocity."""
    import torch
    index = env.common_step_counter - 1
    if index != env._paired_push_count:
        raise RuntimeError('Push event did not execute once per NAV step.')
    env._paired_push_count += 1
    delta = env._paired_pushes[index]
    ids = torch.nonzero(delta.any(dim=1), as_tuple=True)[0]
    if ids.numel():
        robot = env.scene['robot']
        velocity = robot.data.root_vel_w[ids].clone()
        velocity[:, :2] += delta[ids]
        robot.write_root_velocity_to_sim(velocity, env_ids=ids)
    # Automatic resets consume a variable number of draws. Re-align observation
    # noise immediately before observation_manager.compute for both processes.
    torch.manual_seed(env.cfg.seed + 2 * index + 2)


def build_env(args, out):
    import isaaclab_tasks  # noqa: F401
    import isaaclab_nav_task  # noqa: F401
    from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
    from isaaclab_nav_task.navigation.config.g1.locomotion_profiles import apply_g1_locomotion_profile, apply_g1_loco_latent
    from isaaclab_nav_task.navigation.config.g1.waist_camera_profile import add_navigation_waist_camera
    from isaaclab_nav_task.navigation.config.g1.terrain_profiles import apply_g1_terrain_profile
    from isaaclab_nav_task.navigation.config.g1.simple_navigation_relaxed_profile import apply_simple_navigation_relaxed_profile
    from isaaclab_nav_task.navigation.config.g1.dual_camera_profile import apply_dual_camera_profile
    from isaaclab_nav_task.navigation.config.g1.arm_observation_profile import apply_arm_observation_profile
    from isaaclab_nav_task.navigation.config.g1.collision_free_arrival_profile import apply_collision_free_arrival_profile
    from isaaclab_nav_task.navigation.config.g1.guided_profile import (
        apply_guided_profile, checkpoint_uses_guided_navigation, configure_arm_sweep,
        checkpoint_uses_path_recovery, configure_path_recovery,
    )
    from scripts.train_simple7_spread4 import _make_spread_scene

    if not checkpoint_uses_guided_navigation(args.checkpoint):
        raise ValueError('Expected a guided 5194-D checkpoint and its original params/env.yaml.')
    task = 'Isaac-Nav-PPO-G1-v0'
    cfg = load_cfg_from_registry(task, 'env_cfg_entry_point')
    agent = load_cfg_from_registry(task, 'rsl_rl_cfg_entry_point')
    add_navigation_waist_camera(cfg, evaluation=False)
    apply_g1_locomotion_profile(cfg, 'dd_gait')
    apply_g1_loco_latent(cfg, False)
    cfg.scene.num_envs = args.num_envs
    cfg.seed = agent.seed = args.seed
    cfg.sim.device = agent.device = args.device
    apply_g1_terrain_profile(cfg, 'room_avoidance_simple7')
    apply_simple_navigation_relaxed_profile(cfg)
    apply_dual_camera_profile(cfg, agent)
    cfg.commands.robot_goal.simple7_goal_yaw_probability = 0.
    apply_collision_free_arrival_profile(cfg)
    apply_arm_observation_profile(cfg, agent)
    apply_guided_profile(cfg, agent)
    configure_arm_sweep(cfg, enabled=args.worker != 'baseline', guard=args.worker == 'guard', diagnostics=True)
    if checkpoint_uses_path_recovery(args.checkpoint):
        configure_path_recovery(cfg)
    cfg.navigation_failure_diagnostics = cfg.arm_episode_jsonl = cfg.arm_first_episode_only = True
    cfg.navigation_metrics_window = args.num_envs
    cfg.log_dir = str(out)
    agent.policy.action_noise_min_std, agent.policy.action_noise_max_std = .05, .6
    push = cfg.events.push_robot
    if push.params['velocity_range'] != {'x': (-.5, .5), 'y': (-.5, .5)} or push.interval_range_s != (.2, 5.):
        raise ValueError('The stage-1 push distribution has changed; update the paired schedule.')
    push.func = fixed_push
    push.interval_range_s = (NAV_DT, NAV_DT)
    push.is_global_time = True
    env = _make_spread_scene(task, cfg=cfg, render_mode=None, spread4_stage=1,
                             spread4_layout=getattr(args, 'spread4_layout', 'original'))
    return RslRlVecEnvWrapper(env, clip_actions=agent.clip_actions), agent


def initial_state(env):
    robot = env.scene['robot']
    cmd = env.command_manager.get_term('robot_goal')
    terrain = env.scene.terrain
    origins = terrain.terrain_origins[terrain.terrain_levels, terrain.terrain_types]
    tensors = dict(origins=origins, root_state=robot.data.root_state_w, joint_pos=robot.data.joint_pos,
                   joint_vel=robot.data.joint_vel, start=robot.data.root_pos_w - origins,
                   goal=cmd.goal_position_world - origins, paths=cmd.path_waypoints_local,
                   materials=robot.root_physx_view.get_material_properties())
    delays = env.delay_manager
    for key in ('lin_vel', 'ang_vel', 'projected_gravity', 'target_position'):
        tensors['delay_' + key] = getattr(delays, '_delay_' + key).time_lags
    for name in ('raycast_camera', 'waist_depth_camera'):
        camera = env.scene.sensors[name]
        tensors['delay_' + name] = delays._delay_depth_buffers[name].time_lags
        tensors['position_' + name] = camera._offset_pos
        tensors['orientation_' + name] = camera._offset_quat
    state = {k: v.detach().cpu().numpy().copy() for k, v in tensors.items()}
    if not (np.allclose(state['start'][:, 0], -13.325, atol=.005)
            and np.allclose(state['goal'][:, 0], 13.325, atol=.005)):
        raise ValueError('Not the expected spread4e left-to-right starts and goals.')
    return state


def rollout(args, vec, agent, out):
    import torch
    from isaaclab_nav_task.navigation.training_metrics import GuidedNavigationRunner

    base = vec.unwrapped
    base._paired_pushes = torch.as_tensor(np.load(args.output / 'pushes.npy'), device=base.device)
    base._paired_push_count = 0
    if base.max_episode_length != STEPS or not math.isclose(base.step_dt, NAV_DT) or base.common_step_counter:
        raise ValueError('Expected fresh 120 s, 5 Hz environment.')
    runner = GuidedNavigationRunner(vec, agent.to_dict(), log_dir=None, device=agent.device)
    weights = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    runner.alg.policy.load_state_dict(weights['model_state_dict'], strict=True)
    policy = runner.get_inference_policy(device=base.device)
    reset = runner.get_policy_reset()
    obs = vec.get_observations()
    if obs['policy'].shape[-1] != 5194:
        raise ValueError('Expected a 5194-D guided actor.')
    state = initial_state(base)
    np.savez_compressed(out / 'starts.npz', **state)
    control, treatment = GUARD_PAIR if args.compare_guard else DEFAULT_PAIR
    if args.worker == treatment:
        with np.load(args.output / control / 'starts.npz') as original:
            check_pairs(original, state)
    n = base.num_envs
    pending = torch.ones(n, dtype=torch.bool, device=base.device)
    end_steps = torch.zeros(n, dtype=torch.long, device=base.device)
    trace = []
    with torch.inference_mode():
        for i in range(STEPS):
            torch.manual_seed(args.seed + 2 * i + 1)
            obs, _, done, _ = vec.step(policy(obs))
            done = done.bool().reshape(-1)
            if args.worker != 'baseline':
                decision = base._arm_sweep_decision
                trace.append(torch.column_stack([pending, decision['choice'], decision['blocked'],
                                                 decision['valid'], decision['replan_requested'], decision['replanned'],
                                                 decision['observed_points'], decision['no_safe_candidate'],
                                                 decision['override'], decision['predicted_command'], decision['clearance']]))
            end_steps[pending & done] = i + 1
            pending &= ~done
            reset(done)
            if not pending.any():
                break
            if (i + 1) % 50 == 0:
                print(f'[{args.worker}] {i + 1}/{STEPS} steps, {int((~pending).sum())}/{n} finished', flush=True)
    if pending.any() or base._paired_push_count != i + 1:
        raise RuntimeError('Missing endings or push steps; refusing partial evaluation.')
    rows = read_first(out / 'arm_episodes.jsonl', n)
    if [r['common_step'] for r in rows] != end_steps.cpu().tolist():
        raise RuntimeError('Episode logs are not aligned with first episode endings.')
    if trace:
        data = torch.stack(trace, dim=1).cpu().numpy()
        np.savez_compressed(out / 'decisions.npz', active=data[:, :, 0].astype(bool),
                            choice=data[:, :, 1].astype(int), blocked=data[:, :, 2].astype(bool),
                            valid=data[:, :, 3].astype(bool), replan_requested=data[:, :, 4].astype(bool),
                            replanned=data[:, :, 5].astype(bool), observed_points=data[:, :, 6].astype(int),
                            no_safe_candidate=data[:, :, 7].astype(bool), override=data[:, :, 8].astype(bool),
                            predicted_command=data[:, :, 9:12], clearance_m=data[:, :, 12:])


def run_worker(args):
    from isaaclab.app import AppLauncher
    out = args.output / args.worker
    out.mkdir()
    app = AppLauncher(headless=True, enable_cameras=True, device=args.device).app
    try:
        sys.path.insert(0, str(ROOT))
        vec, agent = build_env(args, out)
        try:
            rollout(args, vec, agent, out)
        finally:
            vec.close()
    finally:
        app.close()


def decision_summary(data):
    mask = data['active']
    choice = data['choice'][mask]
    if not choice.size or np.any((choice < 0) | (choice >= len(CHOICES))):
        raise ValueError('Missing or unrecognized sweep decisions.')
    return dict(active_steps=int(mask.sum()), valid_rate=float(data['valid'][mask].mean()),
                blocked_rate=float(data['blocked'][mask].mean()), intervention_rate=float((choice != 0).mean()),
                invalid_brake_steps=int(((choice == 3) & ~data['valid'][mask]).sum()),
                replan_requests=int(data['replan_requested'][mask].sum()), replans=int(data['replanned'][mask].sum()),
                counts=dict(zip(CHOICES, np.bincount(choice, minlength=len(CHOICES)).tolist())))


def contact_decisions(rows, data):
    """Last pre-physics decision for each first upper contact. No object ID inference."""
    events = []
    for row in rows:
        if not row['upper_contact']:
            continue
        i = row['env_id']
        step = row['arm_event']['first_step'] - 1
        if not 0 <= step < data['active'].shape[1] or not data['active'][i, step]:
            raise ValueError('First contact is outside its recorded episode.')
        choice = int(data['choice'][i, step])
        if data['override'][i, step]:
            status = 'terminal_or_hold'
        elif not data['valid'][i, step]:
            status = 'invalid_depth_or_state'
        elif not data['observed_points'][i, step]:
            status = 'empty_obstacle_cloud'
        elif data['no_safe_candidate'][i, step]:
            status = 'no_safe_candidate'
        elif choice == 3:
            status = 'predicted_safe_brake'
        else:
            status = 'predicted_safe_motion'
        recent = slice(max(0, step - 3), step + 1)
        events.append(dict(env_id=i, first_step=step+1, status=status,
                           last_choices=[CHOICES[int(c)] for c in data['choice'][i, recent]],
                           last_cloud_counts=data['observed_points'][i, recent].tolist(),
                           last_commands=data['predicted_command'][i, recent].tolist(),
                           chosen_clearance_m=(float(data['clearance_m'][i, step, choice])
                             if data['valid'][i, step] and data['observed_points'][i, step] else None)))
    return dict(counts=dict(Counter(e['status'] for e in events)), events=events)


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def run_pair(args):
    args.output.mkdir(parents=True, exist_ok=False)
    np.save(args.output / 'pushes.npy', make_pushes(args.seed, args.num_envs))
    from scripts.spread4_layout import scene_dir
    scene = scene_dir(args.spread4_layout)
    tracked = [args.checkpoint, scene / 'navigation.json', scene / 'baked/geometry.npz',
               scene / 'baked/grid.npz', args.output / 'pushes.npy']
    fingerprints = {str(path): digest(path) for path in tracked}
    workers = GUARD_PAIR if args.compare_guard else DEFAULT_PAIR
    control, treatment = workers
    for worker in workers:
        subprocess.run([sys.executable, str(Path(__file__).resolve()), '--worker', worker,
                        *(['--compare_guard'] if args.compare_guard else []),
                        '--checkpoint', str(args.checkpoint), '--output', str(args.output),
                        '--spread4_layout', args.spread4_layout,
                        '--seed', str(args.seed), '--num_envs', str(args.num_envs), '--device', args.device],
                       cwd=ROOT, env=dict(os.environ, PYTHONHASHSEED=str(args.seed)), check=True)
        if any(digest(path) != fingerprints[str(path)] for path in tracked):
            raise ValueError('Checkpoint, scene or push schedule changed during evaluation.')
    with np.load(args.output / control / 'starts.npz') as a, np.load(args.output / treatment / 'starts.npz') as b:
        check_pairs(a, b)
    rows = {name: read_first(args.output / name / 'arm_episodes.jsonl', args.num_envs) for name in workers}
    report = paired_summary(rows[control], rows[treatment], labels=workers)
    for name in workers:
        if name == 'baseline':
            continue
        with np.load(args.output / name / 'decisions.npz') as data:
            arrays = {key: data[key] for key in data.files}
        decisions = decision_summary(arrays)
        report[f'{name}_decisions' if args.compare_guard else 'decisions'] = decisions
        report[f'{name}_upper_contacts'] = contact_decisions(rows[name], arrays)
        for length in (5, 15):
            runs = np.lib.stride_tricks.sliding_window_view(arrays['blocked'] & arrays['active'], length, axis=1) \
                if arrays['active'].shape[1] >= length else None
            decisions[f'episodes_braking_{length}_consecutive_steps'] = (
                int(runs.all(axis=-1).any(axis=-1).sum()) if runs is not None else 0)
    report.update(seed=args.seed, sha256=fingerprints, nav_step_s=NAV_DT, stage=1, layout=args.spread4_layout,
                  definition='First episode per environment. Rates over all episodes, arrival time over successes. '
                             f'Deltas are {treatment} minus {control}. Upper force signals do not identify the partner. '
                             'Deterministic actor means, matched initial conditions and world XY push schedule. '
                             'No guarantee of bit-identical GPU physics or sensor noise.')
    result = args.output / 'paired_summary.json'
    result.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    for key, values in report['paired'].items():
        print(f"{key}: {control} only {values[control + '_only']}, {treatment} only {values[treatment + '_only']}, "
              f"delta {values['delta_pp']:+.2f} pp, paired p={values['exact_p']:.4g}")
    print(result)


def main():
    sys.path.insert(0, str(ROOT))
    from scripts.spread4_layout import ROOMS, saved_layout
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--spread4_layout', choices=tuple(ROOMS), help='Defaults to the checkpoint room.')
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output', type=Path, default=ROOT / 'artifacts/evaluation' /
                        datetime.now().strftime('arm_sweep_%Y%m%d_%H%M%S'))
    parser.add_argument('--num_envs', type=int, default=256)
    parser.add_argument('--seed', type=int, default=1216)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--compare_guard', action='store_true',
                        help='Compare original arm sweep vs arm sweep with guard on the same checkpoint.')
    parser.add_argument('--worker', choices=('baseline', 'sweep', 'guard'), help=argparse.SUPPRESS)
    parser.add_argument('--headless', action='store_true', help='Always enabled for paired evaluation.')
    parser.add_argument('--enable_cameras', action='store_true', help='Always enabled for paired evaluation.')
    args = parser.parse_args()
    if args.worker and args.worker not in (GUARD_PAIR if args.compare_guard else DEFAULT_PAIR):
        parser.error('Worker is not in the selected pair.')
    if args.num_envs <= 0 or not 0 <= args.seed < 2**32:
        parser.error('Expected a positive --num_envs and a 32-bit unsigned --seed.')
    args.checkpoint = args.checkpoint.resolve(strict=True)
    args.spread4_layout = args.spread4_layout or saved_layout(args.checkpoint.parent)
    args.output = args.output.resolve()
    if args.worker:
        run_worker(args)
    else:
        run_pair(args)


if __name__ == '__main__':
    main()
