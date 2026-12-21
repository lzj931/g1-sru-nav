"""Inference-only contract checks for the head+waist navigation policy."""
from __future__ import annotations
import hashlib, json
from pathlib import Path
import torch


def _replace_tail(observations, group, tail):
    copied = observations.clone()
    value = copied[group]
    value[..., -tail:] = 0.0
    return copied


def _check_guided_inputs(base, observations):
    """Check the post-step observation without advancing any sensor history."""
    from isaaclab_nav_task.navigation.mdp.navigation.guided_observations import guided_path

    actor = observations["policy"]
    assert actor.shape == (base.num_envs, 5194) and torch.isfinite(actor[:, 13:34]).all()
    assert observations["critic"].shape == (base.num_envs, 8329)
    manager = base.delay_manager
    if manager.enabled:
        velocity = manager._delay_lin_vel
        measured = velocity.buffer._circular_buffer[velocity.time_lags][:, :2]
        ages = []
        for camera in ("raycast_camera", "waist_depth_camera"):
            depth = manager._delay_depth_buffers[camera]
            prev_count = depth.buffer._circular_buffer.current_length - 1
            ages.append(torch.minimum(depth.time_lags, prev_count))
        expected_ages = torch.stack(ages, dim=-1).float() * base.step_dt
    else:
        measured = base.scene["robot"].data.root_lin_vel_b[:, :2]
        expected_ages = torch.zeros_like(actor[:, 18:20])
    tolerance = base.cfg.navigation_guided["velocity_noise_mps"] + 1e-6
    torch.testing.assert_close(actor[:, 13:15], measured, atol=tolerance, rtol=0)
    torch.testing.assert_close(actor[:, 15:18], base.action_manager.get_term("velocity_command").processed_actions)
    torch.testing.assert_close(actor[:, 18:20], expected_ages)
    torch.testing.assert_close(actor[:, 20:34], guided_path(base))


def _check_sweep_step(base, action_term, dones, previous_decision, nodes_from_joints):
    """Compare the first filtered command, then FK at the matching post-step pose."""
    batch = base.num_envs
    decision = getattr(base, '_arm_sweep_decision', None)
    assert decision is not None and decision is not previous_decision, 'Missing or stale arm sweep decision'
    for key in ('valid', 'blocked', 'override'):
        assert decision[key].shape == (batch,) and decision[key].dtype == torch.bool, key
    for key, shape in (('clearance', (batch, 6)), ('current_clearance', (batch,)),
                       ('predicted_command', (batch, 3))):
        assert decision[key].shape == shape and torch.isfinite(decision[key]).all(), key
    choice = decision['choice']
    assert choice.shape == (batch,) and choice.dtype == torch.long and ((choice >= 0) & (choice < 6)).all()
    executed = action_term.processed_actions
    assert executed.shape == (batch, 3) and torch.isfinite(executed).all()
    # A done environment can already have cleared its command or teleported before
    # env.step() returns. Terminal control and explicit holds supersede filtering.
    live = ~dones.reshape(batch).bool()
    compare = live & ~decision['override']
    valid = compare & decision['valid']
    torch.testing.assert_close(executed[compare], decision['predicted_command'][compare], atol=2e-6, rtol=0.)
    assert (choice[compare & ~decision['valid']] == 3).all(), 'Invalid depth must select braking'

    robot = base.scene['robot']
    ids = [robot.body_names.index(f'{side}_{part}_link') for side in ('left', 'right')
           for part in ('shoulder_pitch', 'elbow', 'wrist_yaw')]
    links = robot.data.body_link_pos_w[:, ids].reshape(batch, 2, 3, 3)
    # Use the simulator's actual wrist frame x-axis as the independent hand reference.
    w, x, y, z = robot.data.body_link_quat_w[:, ids[2::3]].unbind(-1)
    axis = torch.stack((1 - 2*(y*y + z*z), 2*(x*y + w*z), 2*(x*z - w*y)), -1)
    hand = links[:, :, 2] + .10 * axis
    reference = torch.cat((links, hand.unsqueeze(2)), 2)
    actual = nodes_from_joints(robot)
    assert actual.shape == (batch, 2, 4, 3)
    error = (actual[live] - reference[live]).norm(dim=-1)
    assert (error < .005).all(), 'Upper-body FK disagrees with Isaac rigid-link poses by >=5 mm'
    return dict(commands_checked=int(compare.sum()), valid_env_steps=int(valid.sum()),
                blocked_env_steps=int((decision['blocked'] & compare).sum()),
                max_fk_error_m=float(error.max()) if error.numel() else 0.)


def _check_path_recovery_reset(base):
    path = base.command_manager.get_term('robot_goal').path_waypoints_local
    direction = path[:, 1, :2] - path[:, 0, :2]
    assert (direction.norm(dim=-1) > 1e-6).all(), 'Missing initial path segment'
    delta = base.scene['robot'].data.heading_w - torch.atan2(direction[:, 1], direction[:, 0])
    error = torch.atan2(delta.sin(), delta.cos()).abs().max()
    assert error <= torch.pi / 12 + 1e-4, 'Spawn heading differs from initial path by more than 15 degrees'
    assert 'simple_stall' in base.reward_manager.active_terms, 'Missing simple_stall reward'
    weight = base.reward_manager.get_term_cfg('simple_stall').weight
    assert weight == -1.0, 'Expected simple_stall weight of -1.0'
    return dict(max_spawn_heading_error_deg=float(torch.rad2deg(error)), stall_weight=float(weight), recovery_turns=0)


def _check_recovery_turns(decision):
    turn, choice = decision['recovery_turn'], decision['choice']
    assert turn.shape == choice.shape and turn.dtype == torch.bool
    assert (decision['valid'] & ~decision['override'])[turn].all(), 'Recovery bypassed depth validity or override'
    assert ((choice[turn] == 4) | (choice[turn] == 5)).all(), 'Recovery must select a turn candidate'
    selected = decision['clearance'].gather(1, choice[:, None]).squeeze(1)
    assert (selected[turn] >= .045).all(), 'Recovery violated the 4.5 cm sweep clearance'
    return int(turn.sum())


def validate_dual_camera_run(env, runner, checkpoint, report_path, steps=64):
    base = env.unwrapped
    policy = runner.alg.policy
    action_term = base.action_manager.get_term("velocity_command")
    assert getattr(base.cfg, "navigation_dual_camera", {}).get("enabled") is True
    assert policy.num_cameras == 2
    arm40 = getattr(base.cfg, "navigation_arm_observations", {}).get("enabled", False)
    guided = getattr(base.cfg, "navigation_guided", {}).get("enabled", False)
    sweep = getattr(base.cfg, 'arm_sweep_enabled', False)
    if sweep:
        assert guided and arm40
        from isaaclab_nav_task.navigation.mdp.navigation.g1_upper_fk import arm_nodes_from_joints
        sweep_stats = dict(commands_checked=0, valid_env_steps=0, blocked_env_steps=0, max_fk_error_m=0.)
    assert not guided or arm40
    assert policy.num_actor_obs == (5194 if guided else 5173 if arm40 else 5133)
    assert policy.num_critic_obs == (8329 if arm40 else 8289)
    assert runner.current_learning_iteration == 0
    assert not runner.alg.optimizer.state
    if guided:
        assert not runner.alg.risk_optimizer.state
    assert base.cfg.actions.velocity_command.locomotion_profile == "dd_gait"
    assert not any(p.requires_grad for p in action_term.low_level_policy.parameters())
    sensor = base.scene["waist_depth_camera"]
    output = sensor.data.output
    raw = output.get("distance_to_image_plane")
    assert raw is not None and raw.shape[-3:] in ((48, 36, 1), (1, 48, 36))
    assert torch.isfinite(raw).float().mean() > .99
    if base.delay_manager.enabled:
        assert "waist_depth_camera" in base.delay_manager._delay_depth_buffers
    checkpoint_before = hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest() if checkpoint else None
    parameters_before = {k: v.detach().cpu().clone() for k, v in policy.named_parameters()}
    locomotion_before = {k: v.detach().cpu().clone() for k, v in action_term.low_level_policy.named_parameters()}
    forbidden = lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("PPO update is forbidden in dual preflight"))
    runner.learn = runner.alg.update = runner.alg.optimizer.step = forbidden
    if guided:
        runner.alg.risk_optimizer.step = forbidden
    infer = runner.get_inference_policy(device=base.device)
    reset = runner.get_policy_reset(device=base.device)
    observations, _ = env.reset()
    recovery = None
    if getattr(base.cfg, 'path_recovery_enabled', False):
        assert sweep, 'Path recovery requires arm sweep'
        recovery = _check_path_recovery_reset(base)
    if reset is not None:
        reset(torch.ones(base.num_envs, dtype=torch.bool, device=base.device))
    arm_contract = None
    if arm40:
        from .arm_observation_validation import validate_arm_observations
        arm_contract = validate_arm_observations(base, policy, observations)
    if guided:
        _check_guided_inputs(base, observations)
    actions = infer(observations)
    assert torch.isfinite(actions).all()
    zero_waist = _replace_tail(observations, "policy", 2560)
    if reset is not None:
        reset(torch.ones(base.num_envs, dtype=torch.bool, device=base.device))
    waist_zero_actions = infer(zero_waist)
    action_delta = float((actions - waist_zero_actions).abs().mean())
    assert action_delta > 1e-8, "Zeroing the waist feature block did not affect the policy output"
    maximum_command = 0.0
    total_reward = 0.0
    terminal_steps = 0
    for _ in range(steps):
        actions = infer(observations)
        assert torch.isfinite(actions).all()
        if sweep:
            previous_decision = getattr(base, '_arm_sweep_decision', None)
        observations, reward, dones, _ = env.step(actions)
        assert torch.isfinite(reward).all()
        if sweep:
            result = _check_sweep_step(base, action_term, dones, previous_decision, arm_nodes_from_joints)
            for key in ('commands_checked', 'valid_env_steps', 'blocked_env_steps'):
                sweep_stats[key] += result[key]
            sweep_stats['max_fk_error_m'] = max(sweep_stats['max_fk_error_m'], result['max_fk_error_m'])
            if recovery is not None:
                recovery['recovery_turns'] += _check_recovery_turns(base._arm_sweep_decision)
        if guided:
            contact_step, contacts = getattr(base, "_guided_contacts", (None, None))
            assert contact_step == base.common_step_counter, "Missing or stale pre-reset contact snapshot"
            assert contacts is not None and contacts.shape == (base.num_envs, 4) and contacts.dtype == torch.bool
        maximum_command = max(maximum_command, float(action_term.processed_actions[:, :2].norm(dim=1).max()))
        total_reward += float(reward.sum())
        terminal_steps += int(action_term.simple_navigation_controller.active.sum())
        if reset is not None:
            reset(dones)
    if guided:
        _check_guided_inputs(base, observations)
    if sweep:
        assert sweep_stats['valid_env_steps'] > 0, 'Arm sweep had no valid dual-camera frame on a live NAV step'
    assert maximum_command <= .800001
    for key, value in policy.named_parameters():
        assert torch.equal(parameters_before[key], value.detach().cpu()), key
    for key, value in action_term.low_level_policy.named_parameters():
        assert torch.equal(locomotion_before[key], value.detach().cpu()), key
        assert not value.requires_grad and value.grad is None, key
    assert not runner.alg.optimizer.state
    if guided:
        assert not runner.alg.risk_optimizer.state
    if checkpoint:
        assert hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest() == checkpoint_before
    collision_contract = None
    if getattr(base.cfg, "navigation_collision_failure", {}).get("enabled", False):
        from .collision_failure_validation import validate_collision_managers
        collision_contract = validate_collision_managers(env)
    arrival_contract = None
    if getattr(base.cfg, "navigation_success_criteria", {}).get("mode") == "collision_free_arrival":
        from .collision_free_arrival_validation import validate_collision_free_arrival_managers
        arrival_contract = validate_collision_free_arrival_managers(env)
    report = dict(arm_contract=arm_contract, arrival_contract=arrival_contract, collision_contract=collision_contract, complete=True, inference_only=True, training_started=False, learning_forbidden=True,
        inference_steps=steps, num_envs=base.num_envs, camera_order=["head", "waist"],
        waist_sensor_shape=list(raw.shape), actor_observation_dimension=policy.num_actor_obs,
        critic_observation_dimension=policy.num_critic_obs, features_per_camera=2560,
        waist_delay_buffer="waist_depth_camera" in base.delay_manager._delay_depth_buffers,
        waist_affects_policy=action_delta,
        maximum_planar_command_mps=maximum_command, terminal_active_env_steps=terminal_steps,
        total_reward=total_reward, optimizer_state_entries=0, checkpoint=str(checkpoint),
        checkpoint_sha256=checkpoint_before, checkpoint_unchanged=True,
        navigation_parameters_unchanged=True, frozen_locomotion_parameters_unchanged=True,
        caveat="Short dual-camera inference contract check; not a trained-policy performance evaluation.")
    if guided:
        report["guided_contract"] = dict(base.cfg.navigation_guided, live_measurements_match=True)
        report["verified_contact_steps"] = steps
        report["risk_optimizer_state_entries"] = 0
    if sweep:
        report['arm_sweep_contract'] = dict(sweep_stats, first_filtered_commands_match=True,
                                            fk_tolerance_m=.005, finite_predictions=True)
    if recovery is not None:
        report['path_recovery'] = recovery
    destination = Path(report_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, indent=2) + "\n")
    print("[DUAL_CAMERA_PREFLIGHT] " + json.dumps(report), flush=True)
    return report
