"""Opt-in arm-aware navigation; historical checkpoints keep their old inputs."""
from pathlib import Path
import yaml


def checkpoint_uses_arm_observations(checkpoint):
    if checkpoint is None:
        return False
    path = Path(checkpoint).parent / "params/env.yaml"
    if not path.is_file():
        return False
    saved = yaml.load(path.read_text(), Loader=yaml.BaseLoader) or {}
    metadata = saved.get("navigation_arm_observations", {}) or {}
    if str(metadata.get("enabled", "false")).lower() != "true":
        return False
    if (str(metadata.get("version")) != "1" or str(metadata.get("dimension")) != "40"
            or str(metadata.get("embedding_dimension")) != "64"):
        raise ValueError("Unsupported navigation arm observation contract in " + str(path))
    from isaaclab_nav_task.navigation.mdp.navigation.arm_observations import arm_observation_contract
    expected = arm_observation_contract()
    guided = saved.get("navigation_guided", {}) or {}
    if str(guided.get("enabled", "false")).lower() == "true":
        from isaaclab_nav_task.navigation.config.g1.guided_profile import validate_guided_contract
        contract = validate_guided_contract(guided)
        expected["actor_slice"] = contract["arm_slice"]
        for key in ("actor_dimension", "critic_dimension"):
            if str(metadata.get(key)) != str(contract[key]):
                raise ValueError("Guided arm observation dimension differs: " + key)
    for key in ("joint_names", "link_names", "layout", "actor_slice", "critic_slice"):
        if [str(v) for v in metadata.get(key, [])] != [str(v) for v in expected[key]]:
            raise ValueError("Arm checkpoint observation order differs: " + key)
    for key in ("joint_position_scale_rad", "joint_velocity_scale_rad_s", "link_position_scale_m"):
        if float(metadata.get(key, float("nan"))) != expected[key]:
            raise ValueError("Arm checkpoint scale differs: " + key)
    return True


def apply_arm_observation_profile(env_cfg, agent_cfg):
    if not getattr(env_cfg, "navigation_dual_camera", {}).get("enabled", False):
        raise ValueError("Arm observations currently require the head+waist dual-camera navigation profile.")
    if env_cfg.actions.velocity_command.locomotion_profile != "dd_gait" or env_cfg.use_low_level_depth_latent:
        raise ValueError("Arm-aware navigation requires frozen DD gait and --loco_latent off.")
    from isaaclab.managers import ObservationTermCfg
    from isaaclab_nav_task.navigation.mdp.navigation.arm_observations import navigation_arm_state, arm_observation_contract
    env_cfg.observations.policy.arm_state = ObservationTermCfg(func=navigation_arm_state)
    env_cfg.observations.critic.arm_state = ObservationTermCfg(func=navigation_arm_state)
    agent_cfg.policy.arm_state_dim = 40
    agent_cfg.policy.arm_embed_dim = 64
    env_cfg.navigation_arm_observations = arm_observation_contract()
    env_cfg.navigation_dual_camera = dict(env_cfg.navigation_dual_camera,
        actor_dimension=5173, critic_dimension=8329)
    print("[G1] NAV arm40 enabled: actor5173/critic8329, MLP40-64-64; frozen DD gait unchanged.", flush=True)
