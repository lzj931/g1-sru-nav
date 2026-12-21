"""Opt-in waist D435 sensor using the existing waist-locomotion geometry.

Attach before selecting the locomotion profile: DD gait removes the original
locomotion camera, while this independent preview sensor remains in the scene.
This module deliberately adds no policy or critic observations.
"""
from __future__ import annotations

import copy
import math

SENSOR_NAME = "waist_depth_camera"
POSITION_M = (0.1136, 0.0175, 0.0473)
QUATERNION_WXYZ = (0.819152, 0.0, 0.5735764, 0.0)


def add_navigation_waist_camera(env_cfg, *, evaluation: bool):
    """Clone the G1 sensor template without modifying head/locomotion settings."""
    if not hasattr(env_cfg, "use_low_level_depth_latent"):
        raise ValueError("--waist_camera requires a G1 navigation task.")
    template = getattr(env_cfg.scene, "g1_locomotion_depth_camera", None)
    if template is None:
        raise ValueError("Install the waist preview camera before applying the locomotion profile.")
    if getattr(env_cfg.scene, SENSOR_NAME, None) is not None:
        raise ValueError("The waist preview camera has already been installed.")
    from isaaclab_nav_task.navigation.utils.noise.self_mesh_depth import SelfMeshDepthNoiseCfg

    camera = copy.deepcopy(template)
    camera.prim_path = "{ENV_REGEX_NS}/Robot/torso_link"
    camera.offset.pos = POSITION_M
    camera.offset.rot = QUATERNION_WXYZ
    camera.offset.convention = "world"
    camera.ray_alignment = "base"
    camera.update_period = 0.1
    camera.max_distance = 1_000_000.0
    camera.min_distance = 0.1
    camera.debug_vis = False
    camera.traverse_instance_prims = False
    camera.enable_mesh_segmentation = True
    camera.pattern_cfg.focal_length = 1.0
    camera.pattern_cfg.horizontal_aperture = 2 * math.tan(math.radians(45.2) / 2)
    camera.pattern_cfg.vertical_aperture = 2 * math.tan(math.radians(58.06) / 2)
    camera.pattern_cfg.width = 36
    camera.pattern_cfg.height = 48
    camera.data_types = ["distance_to_image_plane"]
    camera.noise_pipeline["depth_normalization"].depth_range = (0.2, 2.0)
    camera.self_mesh_noise = SelfMeshDepthNoiseCfg(apply_probability=0.0 if evaluation else 0.8)
    camera.data_histories = {}
    setattr(env_cfg.scene, SENSOR_NAME, camera)
    env_cfg.navigation_waist_camera_enabled = True
    env_cfg.navigation_waist_camera_policy_input = False
    print("[G1] Waist D435 sensor: torso_link+(0.1136,0.0175,0.0473)m, pitch=70deg, "
          "FOV=45.2x58.06deg, full depth=36x48, 10Hz. "
          "Preview only; NAV still uses its existing head-camera observations.", flush=True)
    return camera
