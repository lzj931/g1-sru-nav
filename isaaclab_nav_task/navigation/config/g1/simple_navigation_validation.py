"""Real-environment, inference-only check for simple7. Never calls PPO update."""
import hashlib
import json
from pathlib import Path
import torch


def validate_simple_run(env, runner, checkpoint, report_path, steps=64):
    from .simple_navigation_profile import REWARD_WEIGHTS
    base = env.unwrapped
    action = base.action_manager.get_term("velocity_command")
    command = base.command_manager.get_term("robot_goal")
    controller = action.simple_navigation_controller
    assert base.cfg.simple_navigation_enabled
    assert base.cfg.room_furniture_enabled
    scene_path = Path(base.cfg.room_avoidance_scene_dir)
    assert scene_path.name == "lab_room_compact"
    scene_navigation = json.loads((scene_path / "navigation.json").read_text())
    assert scene_navigation["room_size_m"] == [14., 9.]
    assert len(scene_navigation["furniture"]) == 6
    assert all(tile["scene_id"] == "lab_room_compact"
               for tile in base.scene.terrain.rough_preview_metadata)
    expected_rewards = dict(REWARD_WEIGHTS)
    collision_config = getattr(base.cfg, "navigation_collision_failure", {})
    if collision_config.get("enabled", False):
        expected_rewards["simple_collision"] = -collision_config["penalty"]
        assert "avoidance_collision" in base.termination_manager.active_terms
    assert set(base.reward_manager.active_terms) == set(expected_rewards)
    assert runner.alg.policy.num_actor_obs == 2573 and runner.alg.policy.num_critic_obs == 5729
    assert runner.current_learning_iteration == 0 and not runner.alg.optimizer.state
    relaxed = bool(getattr(base.cfg, "simple_navigation_relaxed", False))
    arrival_only = getattr(base.cfg, "navigation_success_criteria", {}).get("mode") == "collision_free_arrival"
    assert runner.alg.max_learning_rate == 1e-3
    if relaxed:
        assert checkpoint is not None and base.cfg.policy_initialization["mode"] == "model_only"
        assert runner.alg.min_learning_rate <= runner.alg.learning_rate <= runner.alg.max_learning_rate
        assert not controller.config.final_yaw_required
        assert controller.config.settle_time == (0.0 if arrival_only else .3)
        assert base.cfg.room_avoidance_soft_clearance == .12
    else:
        assert runner.alg.learning_rate == 1e-3
    assert runner.alg.min_learning_rate == 1e-5
    assert controller.config.planar_speed_limit == 0.8
    assert base.cfg.actions.velocity_command.locomotion_profile in ("waist", "dd_gait")
    assert not any(parameter.requires_grad for parameter in action.low_level_policy.parameters())
    assert base.cfg.events.randomize_action_scale is None
    assert base.cfg.events.randomize_low_pass_filter_alpha is None
    assert abs(base.cfg.scene.robot.init_state.pos[2] + .05 - controller.config.standing_base_height) < 1e-6
    checkpoint_before = hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest() if checkpoint is not None else None
    if checkpoint is None:
        assert base.cfg.policy_initialization["mode"] == "random"
        assert base.cfg.policy_initialization["source_checkpoint"] is None
    parameters_before = {k: v.detach().cpu().clone() for k, v in runner.alg.policy.named_parameters()}
    locomotion_before = {k: v.detach().cpu().clone() for k, v in action.low_level_policy.named_parameters()}
    def forbidden(*args, **kwargs):
        raise RuntimeError("Learning is forbidden in simple7 preflight")
    runner.learn = runner.alg.update = runner.alg.optimizer.step = forbidden
    policy = runner.get_inference_policy(device=base.device)
    reset = runner.get_policy_reset(device=base.device)
    maximum_command = 0.0
    sums = {name: 0. for name in base.reward_manager.active_terms}
    successes = 0
    terminal_steps = 0
    with torch.inference_mode():
        observations, _ = env.reset()
        if reset is not None:
            reset(torch.ones(base.num_envs, dtype=torch.bool, device=base.device))
        for index in range(steps):
            if index == steps // 2:
                # Exercise optional yaw / no-yaw braking at valid floor goals.
                # Reset to sampled safe starts, then use the geometry-checked
                # manual-goal API rather than treating an arbitrary walked-to
                # position as a valid geodesic endpoint.
                observations, _ = env.reset()
                if reset is not None:
                    reset(torch.ones(base.num_envs, dtype=torch.bool, device=base.device))
                positions = command.robot.data.root_pos_w[:, :2].cpu().numpy()
                for env_id, xy in enumerate(positions):
                    command.set_goal_world_xy(env_id, xy)
                    command.set_final_yaw(env_id, torch.pi / 2 if env_id % 2 == 0 else None)
                assert bool(((command.goal_position_world[:, :2]
                    - command.robot.data.root_pos_w[:, :2]).norm(dim=1) <= controller.config.goal_radius).all())
                command.simple7_paid.zero_()
                command.simple7_previous_geo.copy_(command.geo_distance_to_goal)
                controller.reset()
                observations = env.get_observations()
            actions = policy(observations)
            if not torch.isfinite(actions).all():
                raise FloatingPointError("Non-finite actor output")
            observations, reward, dones, _ = env.step(actions)
            if not torch.isfinite(reward).all():
                raise FloatingPointError("Non-finite rewards")
            commands = action.processed_actions
            maximum_command = max(maximum_command, float(commands[:, :2].norm(dim=1).max()))
            assert maximum_command <= .800001
            terminal_steps += int(controller.active.sum())
            successes += int(base.termination_manager.get_term("early_termination").sum())
            for name in sums:
                sums[name] += float(base.reward_manager._step_reward[:, base.reward_manager.active_terms.index(name)].sum() * base.step_dt)
            if reset is not None:
                reset(dones)
    assert terminal_steps > 0 or (arrival_only and successes > 0)
    for key, value in runner.alg.policy.named_parameters():
        assert torch.equal(parameters_before[key], value.detach().cpu()), key
    for key, value in action.low_level_policy.named_parameters():
        assert torch.equal(locomotion_before[key], value.detach().cpu()), key
        assert not value.requires_grad and value.grad is None, key
    assert not runner.alg.optimizer.state
    if checkpoint is not None:
        assert hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest() == checkpoint_before
    arrival_contract = None
    if arrival_only:
        from .collision_free_arrival_validation import validate_collision_free_arrival_managers
        arrival_contract = validate_collision_free_arrival_managers(env)
    report = dict(arrival_contract=arrival_contract, complete=True, inference_only=True, training_started=False, learning_forbidden=True,
        inference_steps=steps, num_envs=base.num_envs, reward_terms=expected_rewards,
        scene_id="lab_room_compact", room_size_m=scene_navigation["room_size_m"],
        table_count=2, chair_count=4, stair_groups_forced_bypass=True,
        actor_observation_dimension=2573, critic_observation_dimension=5729,
        learning_rate=runner.alg.learning_rate, min_learning_rate=runner.alg.min_learning_rate,
        max_learning_rate=runner.alg.max_learning_rate, optimizer_state_entries=0,
        checkpoint=str(checkpoint) if checkpoint is not None else None, checkpoint_sha256=checkpoint_before,
        initialization="random" if checkpoint is None else "model_only", checkpoint_loaded=checkpoint is not None,
        frozen_locomotion=base.cfg.actions.velocity_command.locomotion_profile,
        frozen_locomotion_parameters_unchanged=True,
        frozen_locomotion_sha256=base.cfg.actions.velocity_command.low_level_policy_sha256,
        checkpoint_unchanged=True, navigation_parameters_unchanged=True,
        maximum_planar_command_mps=maximum_command, terminal_active_env_steps=terminal_steps,
        terminal_successes=successes, reward_sums=sums,
        simple_navigation_relaxed=relaxed, final_yaw_required=controller.config.final_yaw_required,
        settle_time_s=controller.config.settle_time, soft_clearance_m=base.cfg.room_avoidance_soft_clearance,
        terminal_yaw_soft_timeout_s=controller.config.terminal_yaw_soft_timeout,
        caveat="Short inference and contract checks; not a trained-policy performance evaluation.")
    destination = Path(report_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, indent=2) + "\n")
    print("[SIMPLE7_PREFLIGHT] " + json.dumps(report), flush=True)
    env.close()
    return report
