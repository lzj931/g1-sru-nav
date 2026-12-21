"""Inference-only validation of the low-step training entry, without learning."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import torch


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def forbid_learning(*args, **kwargs):
    raise RuntimeError("Learning and optimizer updates are forbidden in low-step preflight.")


def assert_finite(value):
    if isinstance(value, torch.Tensor):
        if not torch.isfinite(value).all():
            raise FloatingPointError("Non-finite preflight observations, actions or rewards")
    elif hasattr(value, "items"):
        for _, child in value.items():
            assert_finite(child)


def validate_focus_run(env, runner, checkpoint, report_path, steps=64):
    """Use the real TRAIN environment/loader, but execute inference only."""
    from isaaclab_nav_task.navigation.mdp.navigation.room_avoidance import export_avoidance_state

    base = env.unwrapped
    cfg = base.cfg
    command = base.command_manager.get_term("robot_goal")
    assert cfg.room_avoidance_focus and command.cfg.room_avoidance_focus
    assert runner.current_learning_iteration == 0
    assert runner.alg.policy.num_actor_obs == 2573
    assert runner.alg.policy.num_critic_obs == 5729
    assert not runner.alg.optimizer.state
    assert runner.alg.min_learning_rate <= runner.alg.learning_rate <= runner.alg.max_learning_rate
    assert cfg.room_avoidance_root_reserve == 0.275
    assert cfg.room_avoidance_goal_dwell_s == 0.0
    assert not cfg.actions.velocity_command.stair_velocity_enabled
    assert cfg.actions.velocity_command.locomotion_profile == "waist"
    assert not cfg.use_low_level_depth_latent
    expected_weights = {"stair_platform_ramp": 5.0, "main_staircase": 2.0}
    digest_before = file_sha256(checkpoint)
    parameters_before = {key: value.detach().cpu().clone()
                         for key, value in runner.alg.policy.named_parameters()}
    runner.learn = forbid_learning
    runner.alg.update = forbid_learning
    runner.alg.optimizer.step = forbid_learning
    policy = runner.get_inference_policy(device=base.device)
    reset_policy = runner.get_policy_reset(device=base.device)
    with torch.inference_mode():
        observations, _ = env.reset()
        if reset_policy is not None:
            reset_policy(torch.ones(base.num_envs, device=base.device, dtype=torch.bool))
        for _ in range(steps):
            assert_finite(observations)
            actions = policy(observations)
            assert_finite(actions)
            observations, rewards, dones, _ = env.step(actions)
            assert_finite(rewards)
            if reset_policy is not None:
                reset_policy(dones)
    for key, value in runner.alg.policy.named_parameters():
        assert torch.equal(parameters_before[key], value.detach().cpu()), key
    assert not runner.alg.optimizer.state
    assert digest_before == file_sha256(checkpoint)
    state = export_avoidance_state(base)
    sampler = command._position_sampler.summary()
    assert state["stage"] == sampler["stage"] == command.cfg.room_curriculum_stage == 1
    assert sampler["low_obstacle_probability"] == 0.70
    assert sampler["low_obstacle_group_weights"] == expected_weights
    assert sampler["ground_distance_range"] == [2.0, 6.0]
    assert bool(torch.all(command.goal_radius == 6.0))
    report = dict(complete=True, inference_only=True, learning_forbidden=True,
        inference_steps=steps, num_envs=base.num_envs,
        actor_observation_dimension=2573, critic_observation_dimension=5729,
        initialization="model_only", navigation_iteration=0, optimizer_state_entries=0,
        learning_rate=runner.alg.learning_rate, min_learning_rate=runner.alg.min_learning_rate,
        max_learning_rate=runner.alg.max_learning_rate,
        checkpoint=str(Path(checkpoint).resolve()), checkpoint_sha256=digest_before,
        checkpoint_unchanged=True, navigation_parameters_unchanged=True,
        frozen_locomotion="waist", stage=1, maximum_goal_radius=6.0,
        soft_clearance_m=cfg.room_avoidance_soft_clearance,
        strict_root_reserve_m=0.275, sampler=sampler,
        curriculum_completed_episodes=state["completed"], training_started=False)
    destination = Path(report_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print("[LOWSTEP_PREFLIGHT] " + json.dumps(report, ensure_ascii=False), flush=True)
    return report
