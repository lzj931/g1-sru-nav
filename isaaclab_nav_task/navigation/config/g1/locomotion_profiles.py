"""Frozen controller and optional NAV input profiles, including old-run compatibility."""

from pathlib import Path
import hashlib
import json

import torch
import yaml
from isaaclab.managers import EventTermCfg
from isaaclab.utils import math as math_utils

from isaaclab_nav_task.navigation.assets import ISAACLAB_NAV_TASKS_ASSETS_DIR
from isaaclab_nav_task.navigation.utils.noise.self_mesh_depth import SelfMeshDepthNoiseCfg


def resolve_g1_loco_latent(requested: str, checkpoint: str | None) -> bool:
    """Recover the actor's input layout from saved observations, never from camera position."""
    if requested in ("on", "off"):
        return requested == "on"
    if requested != "auto":
        raise ValueError(f"Unknown locomotion latent setting: {requested}")
    if checkpoint is None:
        return False
    params = Path(checkpoint).parent / "params/env.yaml"
    if params.is_file():
        cfg = yaml.load(params.read_text(), Loader=yaml.BaseLoader)
        policy = cfg.get("observations", {}).get("policy", {})
        if "low_level_depth_latent" in policy:
            term = policy["low_level_depth_latent"]
            if isinstance(term, dict):
                return True
            if term is None or str(term).lower() in ("null", "none", "~", ""):
                return False
    raise ValueError(
        f"Cannot infer NAV input layout from {params}. "
        "Pass --loco_latent on for a legacy 32-D latent model, or off for an independent NAV model."
    )


def apply_g1_loco_latent(env_cfg, enabled: bool) -> None:
    """Add/remove the entire 32-D observation term; the low-level controller stays unchanged."""
    if not hasattr(env_cfg, "use_low_level_depth_latent"):
        if enabled:
            raise ValueError("--loco_latent on requires a G1 navigation task.")
        return
    from isaaclab.managers import ObservationTermCfg
    from isaaclab_nav_task.navigation.mdp.observations import low_level_depth_latent

    env_cfg.use_low_level_depth_latent = enabled
    env_cfg.observations.policy.low_level_depth_latent = (
        ObservationTermCfg(func=low_level_depth_latent, params={"action_term": "velocity_command"})
        if enabled else None
    )


def validate_g1_loco_latent_checkpoint(env_cfg, checkpoint: str | None) -> None:
    """Reject incompatible resumes before constructing the physics scene."""
    if checkpoint is None or not hasattr(env_cfg, "use_low_level_depth_latent"):
        return
    # Standalone weights have no authoritative term metadata. Explicit training
    # choices remain usable; the runner's strict state-dict load checks the shapes.
    if not (Path(checkpoint).parent / "params/env.yaml").is_file():
        return
    saved = resolve_g1_loco_latent("auto", checkpoint)
    if saved != env_cfg.use_low_level_depth_latent:
        setting = "on" if saved else "off"
        raise ValueError(
            f"Checkpoint {checkpoint} requires --loco_latent {setting}. "
            "Changing the NAV input layout requires a fresh training run; "
            "do not resume/load old actor weights into the new layout."
        )


def resolve_g1_locomotion_profile(requested: str, checkpoint: str | None) -> str:
    """Read the profile saved alongside a navigation checkpoint; old runs are legacy."""
    if requested != "auto":
        return requested
    if checkpoint is not None:
        params = Path(checkpoint).parent / "params/env.yaml"
        if params.is_file():
            # BaseLoader reads Isaac's Python-tagged YAML as data, never constructing objects.
            cfg = yaml.load(params.read_text(), Loader=yaml.BaseLoader)
            action = cfg.get("actions", {}).get("velocity_command", {})
            profile = action.get("locomotion_profile", "legacy")
            if profile not in ("legacy", "waist", "flat", "dd_gait"):
                raise ValueError(f"Unsupported locomotion profile {profile!r} in {params}")
            return profile
    return "legacy"


def randomize_waist_camera_mount(env, env_ids):
    """Source training's once-per-environment mounting uncertainty (not per-frame noise)."""
    camera = env.scene["g1_locomotion_depth_camera"]
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    count = len(env_ids)
    translation = (2 * torch.rand(count, 3, device=env.device) - 1)
    translation *= torch.tensor((0.005, 0.002, 0.005), device=env.device)
    rotation = (2 * torch.rand(count, 3, device=env.device) - 1)
    rotation *= torch.tensor((0.5, 3.0, 0.5), device=env.device) * (torch.pi / 180)
    delta_quat = math_utils.quat_from_euler_xyz(rotation[:, 0], rotation[:, 1], rotation[:, 2])
    camera._offset_pos[env_ids] = torch.tensor(camera.cfg.offset.pos, device=env.device) + translation
    base_quat = torch.tensor(camera.cfg.offset.rot, device=env.device).expand(count, -1)
    camera._offset_quat[env_ids] = math_utils.quat_mul(base_quat, delta_quat)
    camera.reset(env_ids)


def apply_g1_locomotion_profile(env_cfg, profile: str, *, evaluation: bool = False):
    if profile == "legacy":
        return
    if profile in ("flat", "dd_gait"):
        _apply_dd_gait_profile(env_cfg)
        return
    if profile != "waist":
        raise ValueError(f"Unknown G1 locomotion profile: {profile}")
    camera = env_cfg.scene.g1_locomotion_depth_camera
    if camera is None:
        raise ValueError("--g1_locomotion waist requires a G1 navigation task.")
    action = env_cfg.actions.velocity_command
    policy = Path(ISAACLAB_NAV_TASKS_ASSETS_DIR) / "Policies/locomotion/g1/policy_waist.pt"
    if not policy.is_file():
        raise FileNotFoundError(f"Missing exported waist controller: {policy}")
    action.locomotion_profile = profile
    action.low_level_policy_file = str(policy)
    action.depth_min = 0.2
    action.depth_max = 2.0
    action.depth_crop_start_row = 24
    action.proprio_clip = 100.0
    action.low_level_action_clip = {".*_ankle_roll_joint": 3.0}
    action.low_level_action_clip_default = 10.0
    # Isaac Lab requires non-overlapping regexes, unlike the source's first-match map.
    action.low_level_position_action.scale = {
        ".*_ankle_roll_joint": 0.125, "(?!.*_ankle_roll_joint).*": 0.25,
    }
    camera.offset.pos = (0.1136, 0.0175, 0.0473)
    camera.offset.rot = (0.819152, 0.0, 0.5735764, 0.0)
    # Source ray range and postprocessing range are different. Clipping to 2m
    # before invalid-depth filling and blur would change the trained input.
    camera.max_distance = 1_000_000.0
    camera.traverse_instance_prims = False
    camera.enable_mesh_segmentation = True
    camera.noise_pipeline["depth_normalization"].depth_range = (0.2, 2.0)
    camera.self_mesh_noise = SelfMeshDepthNoiseCfg(apply_probability=0.0 if evaluation else 0.8)
    if not evaluation:
        env_cfg.events.randomize_waist_camera_mount = EventTermCfg(
            func=randomize_waist_camera_mount, mode="startup",
        )
    # The student consumes only the latest frame, not the source's debug history.
    camera.data_histories = {}
    print(f"[G1] Frozen locomotion=waist, policy={policy.name}, camera=torso_link+{camera.offset.pos}, "
          "pitch=70deg, depth=36x48->36x24, range=0.2..2m; navigation camera remains at the head.")


def _apply_dd_gait_profile(env_cfg):
    """Frozen model_34500 profile; retain the chosen map/rewards."""
    if not hasattr(env_cfg, "use_low_level_depth_latent"):
        raise ValueError("dd_gait requires a G1 navigation task")
    policy = Path(ISAACLAB_NAV_TASKS_ASSETS_DIR) / "Policies/locomotion/g1/policy_dd_gait.pt"
    manifest_file = policy.with_suffix(".json")
    expected = "10f62b2fe397569be7ccdada0e3dd5760328bbdf608cf97cb6062c6a9ad8c979"
    if not policy.is_file() or not manifest_file.is_file():
        raise FileNotFoundError(f"Missing verified DD gait model/manifest: {policy}")
    manifest = json.loads(manifest_file.read_text())
    if hashlib.sha256(policy.read_bytes()).hexdigest() != expected or manifest["export_sha256"] != expected:
        raise ValueError("DD gait model differs from the verified packaged export")
    action = env_cfg.actions.velocity_command
    action.locomotion_profile = "dd_gait"
    action.low_level_policy_file = str(policy)
    action.low_level_manifest_file = str(manifest_file)
    action.low_level_policy_sha256 = expected
    action.low_level_source_checkpoint = manifest["source"]["checkpoint"]
    action.low_level_decimation = 4
    action.proprio_clip = 100.0
    action.low_level_action_clip = {".*": 100.0}
    action.low_level_action_clip_default = 100.0
    action.low_level_position_action.scale = 0.25
    action.low_level_position_action.use_default_offset = True
    action.depth_latent_dim = 0
    env_cfg.scene.g1_locomotion_depth_camera = None
    if hasattr(env_cfg.events, "randomize_waist_camera_mount"):
        env_cfg.events.randomize_waist_camera_mount = None
    apply_g1_loco_latent(env_cfg, False)
    print("[G1] Frozen locomotion=dd_gait model34500; 98x10 proprioceptive history, "
          "29 actions at 50Hz, no low-level vision; NAV keeps its head depth camera.")
