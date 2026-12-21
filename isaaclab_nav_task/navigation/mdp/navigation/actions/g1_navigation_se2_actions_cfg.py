from __future__ import annotations

from dataclasses import MISSING
from typing import Callable

from isaaclab.managers.action_manager import ActionTerm, ActionTermCfg
from isaaclab.utils import configclass

from .g1_navigation_se2_actions import G1NavigationSE2Action


@configclass
class G1NavigationSE2ActionCfg(ActionTermCfg):
    """Configuration for hierarchical G1 navigation with a frozen locomotion policy."""

    class_type: type[ActionTerm] = G1NavigationSE2Action
    low_level_decimation: int = 4
    low_level_position_action: ActionTermCfg = MISSING
    low_level_policy_file: str = MISSING
    low_level_policy_sha256: str | None = None
    low_level_source_checkpoint: str | None = None
    low_level_manifest_file: str | None = None
    locomotion_profile: str = "legacy"
    low_level_action_clip: dict[str, float] | None = None
    low_level_action_clip_default: float = 10.0
    proprio_clip: float | None = None
    depth_latent_dim: int = 32
    depth_sensor_name: str = "g1_locomotion_depth_camera"
    use_raw_actions: bool = False
    scale: list[float] = [1.0, 1.0, 1.0]
    offset: list[float] = [0.0, 0.0, 0.0]
    policy_scaling: list[float] = [0.5, 0.25, 1.57]
    policy_offset: list[float] = [0.5, 0.0, 0.0]
    command_min: list[float] = [0.0, -0.5, -1.57]
    command_max: list[float] = [1.0, 0.5, 1.57]
    policy_distr_type: str = "gaussian"
    enable_low_pass_filter: bool = True
    low_pass_filter_alpha: float = 0.5
    simple_navigation_enabled: bool = False
    simple_navigation_contract: dict | None = None
    depth_min: float = 0.2
    depth_max: float = 3.0
    depth_crop_start_row: int = 24

    # Candidate stair command mode. The USD/task integration must supply exact
    # route-aware regions before enabling it. All values below need scene QA.
    stair_velocity_enabled: bool = False
    stair_velocity_target_vx: float = 0.5  # m/s, candidate only
    stair_velocity_max_accel_vx: float = 0.5  # m/s^2, normal transition only
    stair_velocity_exit_confirm_steps: int = 2  # NAV updates, not physics steps
    stair_velocity_max_abs_vy: float | None = None
    stair_velocity_max_abs_wz: float | None = None
    # Pure callback(env) -> bool tensors (N,) on env.device, keys:
    # approach, on_stairs, exit_clear. Must use current pose, selected stair,
    # heading and floor/height. exit_clear means the whole robot has cleared.
    stair_velocity_region_provider: Callable | None = None
