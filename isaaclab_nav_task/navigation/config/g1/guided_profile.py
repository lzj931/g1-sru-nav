"""Opt-in path and motion inputs for the dual-camera, arm-aware G1 actor."""

from pathlib import Path

import yaml


def guided_observation_contract():
    return dict(
        enabled=True, version=1, actor_dimension=5194, critic_dimension=8329,
        velocity_slice=[13, 15], command_slice=[15, 18], camera_age_slice=[18, 20],
        path_slice=[20, 34], arm_slice=[34, 74],
        velocity_noise_mps=0.05, camera_order=["head", "waist"],
        waypoint_count=5, waypoint_spacing_m=1.0, path_distance_scale_m=10.0,
        guided_clearance_m=0.50,
        contact_horizons_steps=[2, 4, 6], contact_regions=["left_arm", "right_arm", "leg", "base"],
        heading_lookahead_m=1.0, risk_warmup_iterations=100,
        observation_order=["state13", "body_vxy_mps", "processed_vx_vy_wz", "camera_age_s",
                           "waypoint_xy[5,2]", "path_tangent_xy", "cross_track", "on_path",
                           "arm40", "head2560", "waist2560"],
    )


def validate_guided_contract(metadata):
    """Validate every deployment-sensitive value in YAML parsed with BaseLoader."""
    expected = guided_observation_contract()
    for key, value in expected.items():
        actual = metadata.get(key)
        if isinstance(value, list):
            valid = isinstance(actual, list) and list(map(str, actual)) == list(map(str, value))
        elif isinstance(value, float):
            try:
                valid = float(actual) == value
            except (TypeError, ValueError):
                valid = False
        else:
            valid = str(actual).lower() == str(value).lower()
        if not valid:
            raise ValueError(f"Guided checkpoint differs for {key}, expected {value!r}, found {actual!r}")
    return expected


def checkpoint_uses_guided_navigation(checkpoint):
    if checkpoint is None:
        return False
    path = Path(checkpoint).parent / "params/env.yaml"
    if not path.is_file():
        return False
    saved = yaml.load(path.read_text(), Loader=yaml.BaseLoader) or {}
    metadata = saved.get("navigation_guided", {}) or {}
    if str(metadata.get("enabled", "false")).lower() != "true":
        return False
    validate_guided_contract(metadata)
    return True


def resolve_arm_sweep(checkpoint, *, enabled=False, guard=False):
    """Restore the saved filter unless a stronger mode was explicitly requested."""
    path = Path(checkpoint).parent / 'params/env.yaml' if checkpoint else None
    if path and path.is_file():
        saved = yaml.load(path.read_text(), Loader=yaml.BaseLoader) or {}
        enabled = enabled or str(saved.get('arm_sweep_enabled', False)).lower() == 'true'
        guard = guard or str(saved.get('arm_guard_enabled', False)).lower() == 'true'
    return enabled or guard, guard


def checkpoint_uses_arm_sweep(checkpoint):
    return resolve_arm_sweep(checkpoint)[0]


def checkpoint_uses_path_recovery(checkpoint):
    path = Path(checkpoint).parent / 'params/env.yaml' if checkpoint else None
    if not path or not path.is_file():
        return False
    saved = yaml.load(path.read_text(), Loader=yaml.BaseLoader) or {}
    return str(saved.get('path_recovery_enabled', False)).lower() == 'true'


def configure_path_recovery(env_cfg, *, training=False):
    """Match reset headings across paired evaluations. Only the guard can intervene."""
    if not getattr(env_cfg, 'navigation_guided', {}).get('enabled'):
        raise ValueError('Path recovery requires guided navigation.')
    if training:
        if not getattr(env_cfg, 'arm_guard_enabled', False):
            raise ValueError('Path recovery training requires --arm_guard.')
        from isaaclab.managers import RewardTermCfg
        from isaaclab_nav_task.navigation.mdp.navigation.simple_navigation_rewards import stall_cost
        env_cfg.rewards.simple_stall = RewardTermCfg(
            func=stall_cost, weight=-1.0, params=dict(grace_s=3.0, progress_m=.15, ramp_s=2.0))
    env_cfg.path_recovery_enabled = True
    print(f'[G1] Path recovery enabled, initial yaw +/-15 deg, stall penalty={training}', flush=True)


def configure_arm_sweep(env_cfg, *, enabled, diagnostics=True, guard=False):
    if not (getattr(env_cfg, 'navigation_guided', {}).get('enabled')
            and getattr(env_cfg, 'simple_navigation_enabled', False)):
        raise ValueError('Arm sweep requires guided G1 simple7 with both cameras and arm state.')
    enabled = bool(enabled or guard)
    env_cfg.arm_guard_enabled = bool(guard)
    env_cfg.arm_sweep_enabled = enabled
    env_cfg.arm_sweep_diagnostics = bool(enabled or diagnostics)
    if env_cfg.arm_sweep_diagnostics:
        env_cfg.navigation_failure_diagnostics = True
    if enabled and getattr(env_cfg.rewards, 'simple_arm_ttc', None) is None:
        from isaaclab.managers import RewardTermCfg
        from isaaclab_nav_task.navigation.mdp.navigation.simple_navigation_rewards import arm_ttc_cost
        env_cfg.rewards.simple_arm_ttc = RewardTermCfg(
            func=arm_ttc_cost, weight=-12., params=dict(warning_distance=.30, horizon_s=.40))
    print(f'[G1] Arm sweep={enabled}, guard={guard}, diagnostics={env_cfg.arm_sweep_diagnostics}', flush=True)


def apply_guided_profile(env_cfg, agent_cfg):
    """Append 21 actor features before the fixed arm and camera tail. Keep critic inputs intact."""
    if (not getattr(env_cfg, "navigation_arm_observations", {}).get("enabled")
            or not getattr(env_cfg, "navigation_dual_camera", {}).get("enabled")
            or agent_cfg.policy.num_cameras != 2 or agent_cfg.policy.arm_state_dim != 40):
        raise ValueError("Guided navigation requires dual cameras and arm observations.")
    from isaaclab.managers import ObservationTermCfg
    from isaaclab.utils.noise import AdditiveUniformNoiseCfg
    from isaaclab_nav_task.navigation.mdp.navigation import guided_observations as obs

    contract = guided_observation_contract()
    policy = env_cfg.observations.policy
    noise = contract["velocity_noise_mps"]
    # Isaac Lab concatenates terms in instance dictionary order. Reinsert both
    # existing tail terms after the new inputs, preserving their sensor configs.
    arm, depth = policy.arm_state, policy.depth_image
    vars(policy).pop("arm_state")
    vars(policy).pop("depth_image")
    policy.guided_velocity = ObservationTermCfg(
        func=obs.guided_body_velocity, noise=AdditiveUniformNoiseCfg(n_min=-noise, n_max=noise)
    )
    policy.guided_command = ObservationTermCfg(func=obs.previous_processed_command)
    policy.guided_camera_age = ObservationTermCfg(func=obs.camera_ages_s)
    policy.guided_path = ObservationTermCfg(func=obs.guided_path)
    policy.arm_state, policy.depth_image = arm, depth

    env_cfg.navigation_guided = contract
    env_cfg.arm_guard_enabled = False
    env_cfg.commands.robot_goal.guided_clearance_m = contract["guided_clearance_m"]
    env_cfg.navigation_arm_observations = dict(
        env_cfg.navigation_arm_observations, actor_slice=contract["arm_slice"],
        actor_dimension=contract["actor_dimension"],
        observation_order="state13 + guided21 (actor) or state32 (critic), arm40, critic time/height, head2560, waist2560",
    )
    env_cfg.navigation_dual_camera = dict(
        env_cfg.navigation_dual_camera, actor_dimension=contract["actor_dimension"]
    )
    print("[G1] Guided actor5194 / critic8329 with body velocity, executed command, frame ages and local path.",
          flush=True)
