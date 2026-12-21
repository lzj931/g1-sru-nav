"""CPU-only checks for substep ordering and episode-local arm diagnostics."""
import importlib.util
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace as NS
import unittest

import torch


path = Path(__file__).resolve().parents[1] / 'isaaclab_nav_task/navigation/mdp/navigation/failure_diagnostics.py'
spec = importlib.util.spec_from_file_location('arm_failure_diagnostics_test', path)
d = importlib.util.module_from_spec(spec)
spec.loader.exec_module(d)


class Scene(NS):
    def __getitem__(self, name):
        return getattr(self, name)


def fixture(n=3):
    names = ['left_elbow_link', 'right_wrist_link', 'left_shoulder_pitch_link', 'pelvis']
    forces = torch.zeros(n, 4, len(names), 3)
    sensor = NS(body_names=names, data=NS(net_forces_w_history=forces))
    robot = NS(data=NS(root_lin_vel_b=torch.zeros(n, 3), root_ang_vel_b=torch.zeros(n, 3)))
    terrain = NS(rough_preview_metadata=[dict(low_obstacle_polygons=[dict(prim='/Room/table_01')])])
    terms = {name: torch.zeros(n, dtype=torch.bool) for name in ('time_out', 'avoidance_collision', 'early_termination')}
    env = NS(cfg=NS(arm_sweep_diagnostics=True, navigation_success_criteria={'mode': 'collision_free_arrival'}),
             scene=Scene(robot=robot, sensors={'contact_forces': sensor}, terrain=terrain), num_envs=n, device='cpu',
             common_step_counter=1, episode_length_buf=torch.full((n,), 367), step_dt=.2,
             termination_manager=NS(active_terms=terms.keys(), get_term=terms.get, dones=torch.zeros(n, dtype=torch.bool)))
    diag = dict(body_low_clearance_m=torch.ones(n), arm_clearance_all_m=torch.full((n,), .4),
                arm_clearance_m=torch.full((n,), float('inf')), arm_obstacle_index=torch.zeros(n, dtype=torch.long),
                leg_collision=torch.zeros(n, dtype=torch.bool))
    state = dict(diagnostics=diag, upper_contact=torch.zeros(n, dtype=torch.bool),
                 boundary=dict(outside_bounds=torch.zeros(n, dtype=torch.bool)))
    return env, state, forces, terms


def observe(env, state):
    d.observe_step(env, state)
    env._simple7_step = (env.common_step_counter, state)


class ArmFailureTests(unittest.TestCase):
    def test_oldest_crossing_not_newest_or_peak_and_precontact_not_postimpact(self):
        env, state, forces, terms = fixture()
        data = env.scene.robot.data
        for i in range(1, 6):
            data.root_lin_vel_b[:] = torch.tensor([.1 * i, -.15, 0.])
            data.root_ang_vel_b[:, 2] = -.25
            state['diagnostics']['arm_clearance_all_m'][:] = 1. - .1 * i
            observe(env, state)
            env.common_step_counter += 1
            env.episode_length_buf += 1
        # An exact 1N shoulder signal and the pelvis signal must both be ignored.
        forces[0, 3, 2, 0] = 1.
        forces[0, 3, 3, 0] = 100.
        forces[0, 2, 0, 0] = 1.1
        forces[0, 0, 1, 0] = 20.
        state['upper_contact'][0] = True
        state['diagnostics']['leg_collision'][0] = True
        state['diagnostics']['arm_clearance_m'][0] = .04
        state['diagnostics']['arm_clearance_all_m'][0] = .02
        data.root_lin_vel_b[:] = 0.
        data.root_ang_vel_b[:] = 0.
        observe(env, state)
        terms['avoidance_collision'][0] = terms['time_out'][1] = terms['early_termination'][2] = True
        env.termination_manager.dones[:] = True
        m = d.collect_completed(env, slice(None))
        self.assertAlmostEqual(m['Outcome/timeout'], 1/3)
        self.assertAlmostEqual(m['Navigation/arrival_time_s'], 1.2)  # not randomized initial length
        self.assertAlmostEqual(m['Diagnostics/arm_upper_contact_rate_all'], 1/3)
        self.assertAlmostEqual(m['Diagnostics/arm_pre_vx_mps'], .5)
        self.assertAlmostEqual(m['Diagnostics/arm_pre_abs_wz_radps'], .25)
        self.assertAlmostEqual(m['Diagnostics/arm_pre_abs_vy_mps'], .15)
        self.assertEqual(m['Failure/reason/leg_contact'], .5)  # original priority remains intact
        stats = env._navigation_episode_statistics
        report = stats.arm.report()
        event, = report['window_contact_events']
        self.assertEqual(event['first_links'], ['left_elbow_link'])
        self.assertEqual(event['first_history_age_steps'], 2)
        self.assertEqual(event['step_peak_force_n'], 20.)
        self.assertEqual(event['sim_low_geometry_category'], 'table')
        self.assertTrue(event['leg_signal_same_nav_step'])
        self.assertEqual(event['contact_step_end']['vx_mps'], 0.)
        self.assertEqual([round(p['sim_arm_clearance_m'], 2) for p in event['pre_contact']], [.5, .6, .7, .8])
        self.assertIn('partner unknown', report['definition'])
        self.assertEqual(report['cumulative']['upper_and_collision'], 1)
        d.collect_completed(env, slice(None))
        self.assertEqual(stats.arm.totals['episodes'], 3)
        self.assertEqual(len(stats.window), 3)

    def test_ties_are_retained_first_contact_is_sticky_and_reset_has_no_preceding_sample(self):
        env, state, forces, terms = fixture(1)
        env.cfg.navigation_metrics_window = 1
        self.assertEqual(d.collect_completed(env, [0])['Diagnostics/window_episodes'], 0.)
        state['upper_contact'][0] = True
        state['diagnostics']['arm_clearance_all_m'][0] = float('inf')
        forces[0, 3, :2, 0] = 1.1
        observe(env, state)
        self.assertEqual(d.collect_completed(env, [0])['Diagnostics/window_episodes'], 0.)
        env.common_step_counter += 1
        env.episode_length_buf += 1
        forces.zero_()
        forces[0, 0, 2, 0] = 8.
        observe(env, state)
        terms['avoidance_collision'][0] = env.termination_manager.dones[0] = True
        m = d.collect_completed(env, [0])
        self.assertEqual(m['Diagnostics/arm_first_both_share'], 1.)
        self.assertEqual(m['Diagnostics/arm_first_multiple_share'], 1.)
        self.assertNotIn('Diagnostics/arm_pre_vx_mps', m)
        arm = env._navigation_episode_statistics.arm
        event, = arm.report()['window_contact_events']
        self.assertEqual(event['first_links'], ['left_elbow_link', 'right_wrist_link'])
        self.assertEqual(event['pre_contact'], [])
        self.assertEqual(event['sim_low_geometry_category'], 'unattributed')
        json.dumps(arm.report(), allow_nan=False)
        env.common_step_counter += 1
        env.episode_length_buf[:] = 1
        observe(env, state)
        m = d.collect_completed(env, [0])
        self.assertEqual(m['Diagnostics/arm_first_shoulder_share'], 1.)
        self.assertEqual(m['Diagnostics/arm_pre_contact_samples'], 0.)
        self.assertEqual(arm.report()['window_upper_contacts'], 1)
        self.assertEqual(arm.totals['upper_contact'], 2)

    def test_disabled_does_not_read_sensors_or_change_metrics(self):
        env, state, _, terms = fixture(1)
        del env.cfg.arm_sweep_diagnostics, env.scene.sensors, env.scene.robot
        terms['time_out'][0] = env.termination_manager.dones[0] = True
        observe(env, state)
        metrics = d.collect_completed(env, [0])
        self.assertNotIn('arm', env._navigation_failure_history)
        self.assertFalse(any(k.startswith('Diagnostics/arm_') for k in metrics))
        self.assertEqual(metrics['Outcome/timeout'], 1.)

    def test_evaluation_jsonl_aligned_to_completed_env_ids_and_not_manual_resets(self):
        env, state, forces, terms = fixture()
        with tempfile.TemporaryDirectory() as tmp:
            env.cfg.arm_episode_jsonl, env.cfg.log_dir = True, tmp
            terms['avoidance_collision'][2] = state['upper_contact'][2] = True
            forces[2, 1, 0, 0] = 1.5
            terms['early_termination'][0] = True
            env.termination_manager.dones[[0, 2]] = True
            observe(env, state)
            d.collect_completed(env, [2, 1, 0])
            d.collect_completed(env, [2])
            env.common_step_counter += 1
            env.episode_length_buf[:] = 1
            terms['avoidance_collision'][2] = state['upper_contact'][2] = False
            terms['time_out'][2] = True
            forces.zero_()
            observe(env, state)
            d.collect_completed(env, [2])
            stats = env._navigation_episode_statistics
            stats.export(tmp, force=True)
            rows = [json.loads(line) for line in (Path(tmp) / 'arm_episodes.jsonl').read_text().splitlines()]
            self.assertEqual([(r['env_id'], r['episode_index'], r['outcome']) for r in rows],
                             [(2, 0, 'collision'), (0, 0, 'success'), (2, 1, 'timeout')])
            self.assertEqual(rows[0]['arm_event']['first_side'], 'left')
            self.assertIsNone(rows[2]['arm_event'])
            self.assertFalse(rows[2]['upper_contact'])
            report = json.loads((Path(tmp) / 'failure_stats.json').read_text())['arm_diagnostics']
            self.assertEqual(report['cumulative']['timeout'], 1)
            self.assertEqual(report['cumulative']['upper_contact'], 1)
            self.assertEqual(report['cumulative']['episodes'], 3)

    def test_first_episode_mode_does_not_mix_in_auto_resets(self):
        env, state, _, terms = fixture(2)
        env.cfg.arm_first_episode_only = True
        terms['early_termination'][0] = env.termination_manager.dones[0] = True
        observe(env, state)
        d.collect_completed(env, [0])
        env.common_step_counter += 1
        env.episode_length_buf[0] = 1
        env.episode_length_buf[1] += 1
        terms['time_out'][1] = env.termination_manager.dones[1] = True
        observe(env, state)
        metrics = d.collect_completed(env, [0, 1])
        self.assertEqual(metrics['Diagnostics/window_episodes'], 2.)
        self.assertEqual(metrics['Outcome/timeout'], .5)


if __name__ == '__main__':
    unittest.main()
