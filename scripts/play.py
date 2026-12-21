#!/usr/bin/env python3
# Copyright (c) 2022-2025, Fan Yang and Per Frivik, ETH Zurich.
# All rights reserved.
#
# SPDX-License-Identifier: MIT

"""Play a trained navigation policy (PPO/MDPO) with automatic checkpoint loading.

Usage:
    python scripts/play.py --task <task_name> [options]

Arguments:
    --task                   Task name (required, typically *-Play-v0 variant)
    --checkpoint             Path to model checkpoint (.pt file)
    --num_envs              Number of parallel environments
    --video                 Enable video recording
    --video_length          Video length in steps (default: 200)

Examples:
    python scripts/play.py --task Isaac-Nav-PPO-G1-Play-v0
    python scripts/play.py --task Isaac-Nav-PPO-G1-Play-v0 --checkpoint path/to/model.pt
    python scripts/play.py --task Isaac-Nav-PPO-G1-Play-v0 --video --num_envs 16

Note: Automatically finds latest checkpoint if --checkpoint not specified.
"""

from __future__ import annotations

import argparse

from isaaclab.app import AppLauncher

# Add argparse arguments
parser = argparse.ArgumentParser(description="Play a trained navigation policy with RSL-RL.")
parser.add_argument("--video", action="store_true", default=False, help="Record videos during play.")
parser.add_argument("--video_length", type=int, default=200, help="Length of the recorded video (in steps).")
parser.add_argument("--num_envs", type=int, default=None, help="Number of environments to simulate.")
parser.add_argument("--seed", type=int, default=None, help="Environment seed used for repeatable evaluation.")
parser.add_argument(
    "--episodes",
    type=int,
    default=0,
    help="Stop after this many completed episodes and print evaluation metrics (0 runs indefinitely).",
)
parser.add_argument(
    "--metrics_json",
    type=str,
    default=None,
    help="Optional JSON path for metrics produced by --episodes.",
)
parser.add_argument(
    "--goal_radius",
    type=float,
    default=None,
    help=(
        "Goal sampling radius (m) for evaluation; goals are drawn within this distance of the spawn "
        "(PLAY freezes the distance curriculum, so it stays fixed)."
    ),
)
parser.add_argument("--task", type=str, default=None, help="Name of the task.")
parser.add_argument("--g1_locomotion", choices=("auto", "legacy", "waist", "dd_gait"), default="auto",
                    help="Frozen G1 controller/camera profile; auto reads the checkpoint run's saved config.")
parser.add_argument("--loco_latent", choices=("auto", "off", "on"), default="auto",
                    help="NAV's optional locomotion features; auto restores the checkpoint's input layout.")
parser.add_argument("--simple7_relaxed", action="store_true",
                    help="Compact-room warm-start variant; position arrival succeeds without a final-yaw requirement.")
parser.add_argument("--goal_yaw_probability", type=float, default=None,
                    help="simple7: fraction of goals with an optional final world-frame yaw (0..1).")
parser.add_argument("--terrain", choices=("legacy", "rough_preview", "mixed_rough", "room", "room_low_obstacles", "room_low_obstacles_v2", "room_avoidance", "room_avoidance_deploy", "room_avoidance_lowstep_focus", "room_avoidance_lowstep_focus_soft", "room_avoidance_simple7"), default="legacy",
                    help="Keep the original map or inspect the locomotion-style terrain preview.")
# LOW_OBSTACLE_EVAL_V1
parser.add_argument("--room_eval_task", default="mixed",
                    choices=("mixed", "ground", "low_obstacle", "stairs", "main_R_forward", "main_R_reverse",
                             "step_ramp_forward", "step_ramp_reverse"),
                    help="Filter room evaluation tasks without changing policy observations.")
parser.add_argument("--episodes_jsonl", type=str, default=None,
                    help="Optional per-episode JSONL output for bounded --episodes evaluation.")
parser.add_argument("--preview_route", default="all",
                    help="Named route within rough_preview, or all to cycle through its local tasks.")
parser.add_argument("--preview_stair_sides", choices=("default", "none"), default="default",
                    help="Keep preview stair side walls/railings, or remove both sides (rough_preview only).")
parser.add_argument("--interactive_goal", action="store_true",
                    help="Drag a goal marker and apply it in the GUI (single waist robot, rough_preview only).")
parser.add_argument("--terrain_overview", action="store_true",
                    help="Start the rough_preview viewer above the complete 46m map.")
parser.add_argument("--checkpoint", type=str, default=None, help="Path to model checkpoint.")
parser.add_argument(
    "--zero_actions",
    action="store_true",
    default=False,
    help="Run play with zero actions and no policy.",
)
parser.add_argument("--export_jit", action="store_true", default=False, help="Export policy as JIT module.")
parser.add_argument("--export_onnx", action="store_true", default=False, help="Export policy as ONNX model.")
parser.add_argument("--waist_camera", action="store_true",
                    help="Add the existing waist D435 sensor for inspection; policy observations are unchanged.")
parser.add_argument('--arm_sweep', action='store_true', help='Enable depth and FK arm filtering for a guided policy.')
parser.add_argument('--arm_guard', action='store_true', help='Add braking and tracking margins; implies --arm_sweep.')
parser.add_argument('--arm_diagnostics', action='store_true', help='Record arm contact diagnostics alone.')
parser.add_argument("--arm_observations", action="store_true",
                    help="Enable NAV arm40; arm-aware checkpoints restore this automatically.")
parser.add_argument("--dual_camera", action="store_true",
                    help="Use head D435i plus waist D435 navigation observations.")
parser.add_argument("--collision_free_arrival", action="store_true",
                    help="Use the new collision-free position-arrival criterion when evaluating an older simple7 model.")
parser.add_argument("--show_waist_depth", action="store_true",
                    help="Show the full waist depth image; also enables --waist_camera.")
parser.add_argument("--show_depth", action="store_true", default=False, help="Show a live depth image window.")
parser.add_argument(
    "--depth_sensor",
    type=str,
    default="raycast_camera",
    help="Scene sensor name to visualize when --show_depth is set.",
)
parser.add_argument(
    "--depth_key",
    type=str,
    default=None,
    help="Depth output key to visualize. Defaults to distance_to_image_plane if available.",
)
parser.add_argument("--depth_env_idx", type=int, default=0, help="Environment index for depth visualization.")
parser.add_argument("--depth_window_scale", type=int, default=8, help="Integer scale factor for the depth window.")
parser.add_argument("--depth_vmin", type=float, default=None, help="Minimum depth value for display normalization.")
parser.add_argument("--depth_vmax", type=float, default=None, help="Maximum depth value for display normalization.")
parser.add_argument(
    "--depth_display_mode",
    type=str,
    default="auto",
    choices=("auto", "network_input", "raw"),
    help=(
        "Depth visualization mode. auto shows distance_to_image_plane like the high-level depth encoder input, "
        "and other depth keys as raw values."
    ),
)
parser.add_argument(
    "--depth_far_white",
    action="store_true",
    default=False,
    help="Display farther depth values as white. Default is near-white inverse depth.",
)
parser.add_argument("--show_camera_frame", action="store_true", default=False, help="Show the camera frame marker.")
parser.add_argument(
    "--camera_frame_sensor",
    type=str,
    default="raycast_camera",
    help="Scene sensor name whose pose is visualized when --show_camera_frame is set.",
)
parser.add_argument("--camera_frame_env_idx", type=int, default=0, help="Environment index for camera frame marker.")
parser.add_argument("--camera_frame_scale", type=float, default=0.12, help="Scale of the camera frame marker.")
parser.add_argument(
    "--show_waypoints",
    action="store_true",
    default=False,
    help=(
        "Show planner-published waypoint paths for all environments. This is diagnostic only "
        "and does not require the policy to observe the path."
    ),
)
parser.add_argument("--waypoint_marker_radius", type=float, default=0.08, help="Radius of waypoint path markers.")
parser.add_argument("--waypoint_z_offset", type=float, default=0.18, help="Vertical offset for waypoint markers.")
parser.add_argument(
    "--actor_only_checkpoint",
    action="store_true",
    default=False,
    help="Load only actor-side checkpoint tensors for inference when critic dimensions changed.",
)

# Append AppLauncher cli args
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
if args_cli.show_waist_depth:
    if args_cli.headless:
        parser.error("--show_waist_depth requires a desktop GUI; use --waist_camera alone for headless inspection.")
    args_cli.waist_camera = True
if args_cli.simple7_relaxed and args_cli.terrain != "room_avoidance_simple7":
    parser.error("--simple7_relaxed requires --terrain room_avoidance_simple7")
if args_cli.goal_yaw_probability is not None:
    if args_cli.terrain != "room_avoidance_simple7" or not 0 <= args_cli.goal_yaw_probability <= 1:
        parser.error("--goal_yaw_probability requires simple7 and a finite value in [0,1].")
if args_cli.room_eval_task != "mixed" and args_cli.terrain not in ("room", "room_low_obstacles", "room_low_obstacles_v2", "room_avoidance", "room_avoidance_deploy", "room_avoidance_lowstep_focus", "room_avoidance_lowstep_focus_soft", "room_avoidance_simple7"):
    parser.error("--room_eval_task requires a room terrain profile.")
if args_cli.room_eval_task == "low_obstacle" and args_cli.terrain not in ("room_low_obstacles", "room_low_obstacles_v2", "room_avoidance", "room_avoidance_deploy", "room_avoidance_lowstep_focus", "room_avoidance_lowstep_focus_soft", "room_avoidance_simple7"):
    parser.error("--room_eval_task low_obstacle requires a low-obstacle or avoidance room profile.")
if (args_cli.terrain in ("room_avoidance", "room_avoidance_deploy", "room_avoidance_lowstep_focus", "room_avoidance_lowstep_focus_soft", "room_avoidance_simple7") and args_cli.room_eval_task not in
        ("mixed", "ground", "low_obstacle")):
    parser.error("Avoidance room profiles evaluate ground/low_obstacle tasks only; use the original room profile for stairs.")
if args_cli.episodes_jsonl and args_cli.episodes <= 0:
    parser.error("--episodes_jsonl requires a positive --episodes count.")
if args_cli.preview_stair_sides != "default" and args_cli.terrain != "rough_preview":
    parser.error("--preview_stair_sides requires --terrain rough_preview.")
if args_cli.interactive_goal:
    if args_cli.terrain != "rough_preview" or args_cli.num_envs not in (None, 1):
        parser.error("--interactive_goal requires --terrain rough_preview and --num_envs 1.")
    if args_cli.headless or args_cli.zero_actions or args_cli.episodes != 0:
        parser.error("--interactive_goal requires GUI policy playback and --episodes 0.")

# Always enable cameras
args_cli.enable_cameras = True

# Launch simulation
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

# Import after launching simulation
import gymnasium as gym
import json
import math
import os
import re
import torch
import time

from rsl_rl.runners import OnPolicyRunner

# Import Isaac Lab extensions
import isaaclab_tasks  # noqa: F401
import isaaclab_nav_task  # noqa: F401

from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab_rl.rsl_rl import RslRlBaseRunnerCfg, RslRlVecEnvWrapper


def find_latest_checkpoint(log_path: str, checkpoint_pattern: str = "model_.*.pt") -> str:
    """Find the latest checkpoint file in the log directory.

    Args:
        log_path: Base log directory path
        checkpoint_pattern: Regex pattern for checkpoint files

    Returns:
        Path to the latest checkpoint file
    """
    # Find all run directories
    if not os.path.exists(log_path):
        raise ValueError(f"Log path does not exist: {log_path}")

    run_dirs = []
    for entry in os.scandir(log_path):
        if entry.is_dir() and re.match(r"\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2}", entry.name):
            run_dirs.append(entry.name)

    if not run_dirs:
        raise ValueError(f"No run directories found in: {log_path}")

    checkpoint_regex = re.compile(checkpoint_pattern)

    def checkpoint_sort_key(filename: str) -> tuple[int, int | str]:
        iteration_match = re.search(r"(\d+)(?=\.pt$)", filename)
        if iteration_match is not None:
            return (1, int(iteration_match.group(1)))
        return (0, filename)

    # A just-created run can be newer than the latest completed checkpoint.
    # Search runs newest-first and return the first run containing a match.
    for run_name in sorted(run_dirs, reverse=True):
        run_path = os.path.join(log_path, run_name)
        checkpoint_files = [filename for filename in os.listdir(run_path) if checkpoint_regex.match(filename)]
        if checkpoint_files:
            latest_checkpoint = max(checkpoint_files, key=checkpoint_sort_key)
            return os.path.join(run_path, latest_checkpoint)

    raise ValueError(f"No checkpoint files matching '{checkpoint_pattern}' found under: {log_path}")


def _load_actor_only(policy, model_state_dict: dict[str, torch.Tensor]) -> None:
    """Load actor-side tensors whose names and shapes match the current module."""

    model_state_dict = dict(model_state_dict)
    if hasattr(policy, "log_std") and "log_std" not in model_state_dict and "std" in model_state_dict:
        model_state_dict["log_std"] = model_state_dict["std"].clamp_min(1.0e-7).log()
    elif hasattr(policy, "std") and "std" not in model_state_dict and "log_std" in model_state_dict:
        model_state_dict["std"] = model_state_dict["log_std"].exp()

    actor_prefixes = (
        "actor.",
        "memory_a.",
        "linear_dropout_actor.",
        "attn_image_net.",
        "attn_bev_actor.",
        "bev_cnn_a.",
        "attn_height_actor.",
        "actor_obs_normalizer.",
    )
    actor_exact = {"log_std", "std"}
    target_state_dict = policy.state_dict()
    actor_state_dict = {}
    skipped = []

    for key, value in model_state_dict.items():
        if key not in actor_exact and not key.startswith(actor_prefixes):
            continue
        target_value = target_state_dict.get(key)
        if target_value is None or target_value.shape != value.shape:
            skipped.append(key)
            continue
        actor_state_dict[key] = value

    if not actor_state_dict:
        raise RuntimeError("No compatible actor tensors were found in the checkpoint.")

    policy.load_state_dict(actor_state_dict, strict=False)
    print(f"[INFO] Loaded {len(actor_state_dict)} actor checkpoint tensors.")
    if skipped:
        print(f"[INFO] Skipped {len(skipped)} actor tensors with missing/mismatched shapes: {skipped[:8]}")


def load_checkpoint(runner: OnPolicyRunner, checkpoint_path: str, actor_only: bool = False, dual_camera: bool = False) -> None:
    """Load a native checkpoint, with strict single-to-dual migration when requested."""

    print(f"[INFO] Loading checkpoint from: {checkpoint_path}")
    if dual_camera:
        if getattr(runner.alg.policy, "arm_state_dim", 0):
            from scripts.arm_state_transfer import load_arm_aware_weights as load_navigation_weights
        else:
            from scripts.dual_camera_transfer import load_dual_camera_weights as load_navigation_weights
        metadata = load_navigation_weights(runner.alg.policy, checkpoint_path)
        runner.current_learning_iteration = 0
        print(f"[G1 dual-camera transfer] {metadata}")
        return

    if actor_only:
        loaded_dict = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        _load_actor_only(runner.alg.policy, loaded_dict["model_state_dict"])

        secondary_policy = getattr(runner.alg, "policy_2", None)
        if secondary_policy is not None:
            secondary_state = loaded_dict.get("model_state_dict_2", loaded_dict["model_state_dict"])
            _load_actor_only(secondary_policy, secondary_state)

        actor_normalizer_state = loaded_dict.get("obs_norm_state_dict")
        if actor_normalizer_state is not None:
            policies = [runner.alg.policy]
            if secondary_policy is not None:
                policies.append(secondary_policy)
            for policy in policies:
                normalizer = getattr(policy, "actor_obs_normalizer", None)
                if normalizer is not None and not isinstance(normalizer, torch.nn.Identity):
                    normalizer.load_state_dict(actor_normalizer_state, strict=False)

        runner.current_learning_iteration = loaded_dict.get("iter", 0)
    else:
        runner.load(checkpoint_path, load_optimizer=False, map_location="cpu")

    print(f"[INFO] Loaded checkpoint from iteration {runner.current_learning_iteration}")


def wilson_interval(successes: int, episodes: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """Wilson score interval for a Bernoulli success rate."""

    if episodes <= 0:
        return 0.0, 0.0
    proportion = successes / episodes
    denominator = 1.0 + z * z / episodes
    center = (proportion + z * z / (2.0 * episodes)) / denominator
    radius = z * math.sqrt(
        proportion * (1.0 - proportion) / episodes + z * z / (4.0 * episodes * episodes)
    ) / denominator
    return max(0.0, center - radius), min(1.0, center + radius)


def export_policy_jit(runner: OnPolicyRunner, checkpoint_path: str):
    """Export policy as JIT module to an 'export' folder next to the checkpoint.

    Args:
        runner: RSL-RL runner instance with loaded policy
        checkpoint_path: Path to the checkpoint file (used to determine export location)
    """
    if getattr(runner.alg.policy, "arm_state_dim", 0):
        raise ValueError("Arm-aware NAV export needs an arm-compatible exporter and deployment FK; checkpoint play is supported.")
    # Determine export directory (create 'export' folder in the same directory as checkpoint)
    checkpoint_dir = os.path.dirname(checkpoint_path)
    export_dir = os.path.join(checkpoint_dir, "export")

    policy = runner.alg.policy
    normalizer = getattr(policy, "actor_obs_normalizer", None)

    # Export using the module's export_jit method
    print(f"[INFO] Exporting JIT policy to: {export_dir}")
    policy.export_jit(path=export_dir, filename="policy.pt", normalizer=normalizer)
    print("[INFO] JIT export complete.")


def export_policy_onnx(runner: OnPolicyRunner, checkpoint_path: str):
    """Export policy as ONNX model to an 'export' folder next to the checkpoint.

    Args:
        runner: RSL-RL runner instance with loaded policy
        checkpoint_path: Path to the checkpoint file (used to determine export location)
    """
    if getattr(runner.alg.policy, "arm_state_dim", 0):
        raise ValueError("Arm-aware NAV export needs an arm-compatible exporter and deployment FK; checkpoint play is supported.")
    # Determine export directory (create 'export' folder in the same directory as checkpoint)
    checkpoint_dir = os.path.dirname(checkpoint_path)
    export_dir = os.path.join(checkpoint_dir, "export")

    policy = runner.alg.policy
    normalizer = getattr(policy, "actor_obs_normalizer", None)

    # Check if the module has export_onnx method
    if not hasattr(policy, "export_onnx"):
        raise NotImplementedError(
            f"ONNX export not implemented for {type(policy).__name__}. Please add an export_onnx method to this module."
        )

    # Export using the module's export_onnx method
    print(f"[INFO] Exporting ONNX policy to: {export_dir}")
    policy.export_onnx(path=export_dir, filename="policy.onnx", normalizer=normalizer)
    print("[INFO] ONNX export complete.")


class DepthImageViewer:
    """Live sensor-depth viewer, including environments with headless OpenCV."""

    def __init__(
        self,
        env,
        sensor_name: str,
        depth_key: str | None,
        env_idx: int,
        scale: int,
        vmin: float | None,
        vmax: float | None,
        display_mode: str,
        near_white: bool,
    ):
        import cv2

        self._cv2 = cv2
        self._scene = env.unwrapped.scene
        self._sensor_name = sensor_name
        self._depth_key = depth_key
        self._env_idx = env_idx
        self._scale = max(1, scale)
        self._vmin = vmin
        self._vmax = vmax
        self._display_mode = display_mode
        self._near_white = near_white
        self._window_name = f"{sensor_name}/{depth_key or 'auto'}"
        from depth_view_window import DepthViewWindow
        self._window = DepthViewWindow(self._window_name, cv2_module=cv2)

    def _resolve_depth_key(self, output: dict[str, torch.Tensor]) -> str:
        if self._depth_key is not None:
            return self._depth_key
        for key in ("distance_to_image_plane_noised", "distance_to_image_plane", "distance_to_camera"):
            if key in output:
                return key
        raise KeyError(f"No depth image key found in sensor output keys: {list(output.keys())}")

    def _resolve_display_mode(self, depth_key: str) -> str:
        if self._display_mode != "auto":
            return self._display_mode
        if depth_key == "distance_to_image_plane":
            return "network_input"
        return "raw"

    def _network_input_image(self, depth: torch.Tensor, depth_key: str):
        finite_depth = depth[torch.isfinite(depth)]
        raw_min = float(finite_depth.min()) if finite_depth.numel() > 0 else 0.0
        raw_max = float(finite_depth.max()) if finite_depth.numel() > 0 else 0.0

        min_depth = 0.25 if self._vmin is None else self._vmin
        max_depth = 10.0 if self._vmax is None else self._vmax
        if max_depth - min_depth < 1.0e-6:
            image = torch.zeros_like(depth, dtype=torch.uint8)
            invalid_ratio = 1.0
        else:
            processed = torch.nan_to_num(depth, nan=50.0, posinf=50.0, neginf=0.0)
            processed[(processed > max_depth) | (processed < min_depth)] = 0.0
            valid_mask = processed > 0.0
            normalized = ((processed - min_depth) / (max_depth - min_depth)).clamp(0.0, 1.0)
            if self._near_white:
                normalized = 1.0 - normalized
            normalized[~valid_mask] = 0.0
            image = (normalized * 255.0).to(torch.uint8)
            invalid_ratio = 1.0 - float(valid_mask.float().mean())

        label = (
            f"{depth_key} network_input raw[{raw_min:.2f},{raw_max:.2f}] "
            f"range[{min_depth:.2f},{max_depth:.2f}] invalid[{invalid_ratio * 100.0:.0f}%]"
        )
        return image, label

    def _raw_image(self, depth: torch.Tensor, depth_key: str):
        finite_mask = torch.isfinite(depth)
        finite_depth = depth[finite_mask]
        fill_value = float(finite_depth.max()) if finite_depth.numel() > 0 else 0.0
        raw_min = float(finite_depth.min()) if finite_depth.numel() > 0 else 0.0
        raw_max = fill_value
        depth = torch.nan_to_num(depth, nan=0.0, posinf=fill_value, neginf=0.0)

        min_value = raw_min if self._vmin is None else self._vmin
        max_value = raw_max if self._vmax is None else self._vmax
        if max_value - min_value < 1.0e-6:
            image = torch.zeros_like(depth, dtype=torch.uint8)
        else:
            normalized = ((depth - min_value) / (max_value - min_value)).clamp(0.0, 1.0)
            if self._near_white:
                normalized = 1.0 - normalized
            normalized[~finite_mask] = 0.0
            image = (normalized * 255.0).to(torch.uint8)

        label = f"{depth_key} raw raw[{raw_min:.2f},{raw_max:.2f}] disp[{min_value:.2f},{max_value:.2f}]"
        return image, label

    def update(self) -> bool:
        sensor = self._scene[self._sensor_name]
        output = sensor.data.output
        depth_key = self._resolve_depth_key(output)
        depth = output[depth_key][self._env_idx].detach()
        if depth.ndim == 3 and depth.shape[-1] == 1:
            depth = depth.squeeze(-1)
        depth = depth.float().cpu()
        display_mode = self._resolve_display_mode(depth_key)
        if display_mode == "network_input":
            image, label = self._network_input_image(depth, depth_key)
        else:
            image, label = self._raw_image(depth, depth_key)

        image_np = image.numpy()
        if self._scale != 1:
            image_np = self._cv2.resize(
                image_np,
                (image_np.shape[1] * self._scale, image_np.shape[0] * self._scale),
                interpolation=self._cv2.INTER_NEAREST,
            )
        image_np = self._cv2.cvtColor(image_np, self._cv2.COLOR_GRAY2BGR)
        self._cv2.putText(
            image_np,
            label,
            (6, 16),
            self._cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (255, 255, 255),
            1,
            self._cv2.LINE_AA,
        )
        return self._window.show(image_np)

    def close(self):
        self._window.close()


class CameraFrameViewer:
    """Frame marker that follows the actual pose reported by a camera/ray-caster sensor."""

    def __init__(self, env, sensor_name: str, env_idx: int, scale: float):
        from isaaclab.markers import VisualizationMarkers
        from isaaclab.markers.config import FRAME_MARKER_CFG

        marker_cfg = FRAME_MARKER_CFG.copy()
        marker_cfg.prim_path = f"/Visuals/{sensor_name}_actual_frame"
        marker_cfg.markers["frame"].scale = (scale, scale, scale)
        self._visualizer = VisualizationMarkers(marker_cfg)
        self._visualizer.set_visibility(True)
        self._scene = env.unwrapped.scene
        self._sensor_name = sensor_name
        self._env_idx = env_idx

    def update(self):
        sensor = self._scene[self._sensor_name]
        data = sensor.data
        pos_w = data.pos_w[self._env_idx : self._env_idx + 1]
        if hasattr(data, "quat_w_world"):
            quat_w = data.quat_w_world[self._env_idx : self._env_idx + 1]
        else:
            quat_w = data.quat_w[self._env_idx : self._env_idx + 1]
        self._visualizer.visualize(translations=pos_w, orientations=quat_w)


class PlannerWaypointViewer:
    """Marker viewer for planner paths, independent of policy observations."""

    def __init__(self, env, command_name: str, marker_radius: float, z_offset: float):
        import isaaclab.sim as sim_utils
        from isaaclab.markers import VisualizationMarkers, VisualizationMarkersCfg

        marker_cfg = VisualizationMarkersCfg(
            prim_path="/Visuals/Planner/waypoint_path",
            markers={
                "waypoint": sim_utils.SphereCfg(
                    radius=marker_radius,
                    visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.0, 0.85, 1.0)),
                )
            },
        )
        self._visualizer = VisualizationMarkers(marker_cfg)
        self._visualizer.set_visibility(True)
        self._env = env.unwrapped
        self._command_name = command_name
        self._z_offset = z_offset

    def _local_xy_to_cell(self, xy: torch.Tensor, geodesic) -> tuple[torch.Tensor, torch.Tensor]:
        x, y = xy[..., 0], xy[..., 1]
        j = (x + geodesic.full_size / 2 - geodesic.border) / geodesic.cell_size - 0.5
        i = (geodesic.grid_h - 1) - ((y + geodesic.full_size / 2 - geodesic.border) / geodesic.cell_size - 0.5)
        i = i.round().long().clamp(0, geodesic.grid_h - 1)
        j = j.round().long().clamp(0, geodesic.grid_w - 1)
        return i, j

    def _world_waypoints(self) -> torch.Tensor | None:
        cmd = self._env.command_manager._terms.get(self._command_name)
        if cmd is None or not hasattr(cmd, "path_waypoints_local"):
            return None

        wp_local = cmd.path_waypoints_local
        if wp_local.numel() == 0:
            return None

        terrain = self._env.scene.terrain
        origins = terrain.terrain_origins[terrain.terrain_levels, terrain.terrain_types].to(wp_local.device)
        pts = torch.zeros(wp_local.shape[0], wp_local.shape[1], 3, device=wp_local.device)
        pts[..., :2] = wp_local + origins[:, None, :2]

        geodesic = getattr(cmd, "_geodesic", None)
        sampler = getattr(cmd, "_position_sampler", None)
        if hasattr(cmd, "path_surface_heights"):
            pts[..., 2] = origins[:, None, 2] + cmd.path_surface_heights(wp_local)
        elif geodesic is not None and hasattr(geodesic, "surface_height"):
            terrain_ids = (terrain.terrain_levels * cmd.num_terrain_cols + terrain.terrain_types).to(wp_local.device)
            waypoint_terrain_ids = terrain_ids[:, None].expand(wp_local.shape[:2])
            pts[..., 2] = origins[:, None, 2] + geodesic.surface_height(waypoint_terrain_ids, wp_local)
        elif geodesic is not None and sampler is not None and hasattr(sampler, "cell_z"):
            terrain_ids = (terrain.terrain_levels * cmd.num_terrain_cols + terrain.terrain_types).to(wp_local.device)
            cell_i, cell_j = self._local_xy_to_cell(wp_local, geodesic)
            pts[..., 2] = origins[:, None, 2] + sampler.cell_z[terrain_ids[:, None], cell_i, cell_j]
        else:
            pts[..., 2] = self._env.scene["robot"].data.root_pos_w[:, None, 2]

        pts[..., 2] += self._z_offset
        return pts.reshape(-1, 3)

    def update(self):
        pts = self._world_waypoints()
        if pts is not None:
            self._visualizer.visualize(translations=pts)


def avoidance_evaluation_criteria(env_cfg):
    """Describe the active goal/bypass proxy without claiming collision truth."""
    criteria = getattr(env_cfg, "navigation_success_criteria", {})
    if criteria.get("mode") == "collision_free_arrival":
        return dict(
            navigation_success_criteria=criteria,
            goal_xy_threshold_m=criteria["goal_radius_m"],
            goal_height_tolerance_m=criteria["goal_height_tolerance_m"],
            goal_dwell_s=0.0, stopped_motion_required=False, final_yaw_required=False,
            geometry_is_success_requirement=False,
            all_scene_low_obstacles_bypass_required=False,
            success_is_physical_collision_ground_truth=False,
            success_definition="enter goal XY radius at correct floor height with no detected episode collision; "
                               "no stop, yaw or dwell requirement; geometry/root-reserve crossings do not invalidate success; "
                               "collision, fall, drop, timeout and outside-bounds remain failures. "
                               "Collision uses the existing contact-force detector, not exact contact-pair ground truth.",
        )
    all_low = bool(getattr(env_cfg, "room_avoidance_forbid_all_low", False))
    dwell = float(getattr(env_cfg, "room_avoidance_goal_dwell_s", 4.0))
    command_cfg = env_cfg.commands.robot_goal
    arrival = ("correct goal XY/height with no required dwell" if dwell == 0.0 else
               f"correct goal XY/height with continuous actual dwell longer than {dwell:g}s")
    if getattr(env_cfg, "simple_navigation_enabled", False):
        arrival = "correct goal XY/height, actual stopped motion >=0.5s, optional final yaw error <=10deg"
    return dict(
        goal_dwell_s=dwell,
        goal_xy_threshold_m=float(command_cfg.at_goal_threshold),
        goal_height_tolerance_m=float(getattr(command_cfg, "room_goal_height_tolerance", 0.25)),
        all_scene_low_obstacles_bypass_required=all_low,
        low_obstacle_height_limit_m=(float(env_cfg.room_avoidance_low_height_limit) if all_low else None),
        low_obstacle_root_reserve_m=(float(env_cfg.room_avoidance_root_reserve) if all_low else None),
        forced_bypass_obstacle_groups=list(getattr(env_cfg, "room_avoidance_forced_bypass_groups", ())),
        soft_clearance_m=float(getattr(env_cfg, "room_avoidance_soft_clearance", 0.12)),
        success_is_physical_collision_ground_truth=False,
        success_definition=(arrival + "; whole-episode conservative geometry/attributed leg-contact "
                            "compliance and no other termination; unsafe goal, nonfloor excursion "
                            "and timeout are failures. Proxy checks do not establish physical collision ground truth."),
    )


def main():
    """Play navigation policy with RSL-RL."""
    # Parse command-line arguments
    spec = gym.spec(args_cli.task)
    env_cfg_class = spec.kwargs.get("env_cfg_entry_point")
    agent_cfg_class = spec.kwargs.get("rsl_rl_cfg_entry_point")

    # Instantiate the configs
    env_cfg: ManagerBasedRLEnvCfg = env_cfg_class()
    agent_cfg: RslRlBaseRunnerCfg = agent_cfg_class()

    # Override config from command line
    if args_cli.num_envs is not None:
        env_cfg.scene.num_envs = args_cli.num_envs
    if args_cli.interactive_goal:
        env_cfg.scene.num_envs = 1
        # Manual destinations are continuous sessions, not automatic return-to-
        # spawn episodes. Falls and other physical failure terminations remain.
        env_cfg.terminations.early_termination = None
        env_cfg.terminations.time_out = None
    if args_cli.device is not None:
        env_cfg.sim.device = args_cli.device
        agent_cfg.device = args_cli.device

    seed = agent_cfg.seed if args_cli.seed is None else args_cli.seed
    env_cfg.seed = seed
    agent_cfg.seed = seed

    # Resolve the checkpoint before environment construction so environment outputs
    # and videos share the checkpoint run directory.
    log_root_path = os.path.abspath(os.path.join("logs", "rsl_rl", agent_cfg.experiment_name))
    resume_path = None
    if args_cli.zero_actions:
        play_log_dir = os.path.join(log_root_path, "zero_actions")
    else:
        if args_cli.checkpoint:
            resume_path = os.path.abspath(args_cli.checkpoint)
        else:
            resume_path = find_latest_checkpoint(log_root_path, checkpoint_pattern=agent_cfg.load_checkpoint)
        play_log_dir = os.path.dirname(resume_path)
    from scripts.dual_camera_transfer import checkpoint_uses_dual_camera
    saved_dual_camera = checkpoint_uses_dual_camera(resume_path)
    if saved_dual_camera:
        args_cli.dual_camera = True
        args_cli.waist_camera = True
        print("[G1] Auto-detected dual-camera checkpoint; enabling head+waist observations.")
    env_cfg.log_dir = play_log_dir
    # The arm diagnostics below redirect log_dir away from the training run.
    env_cfg.play_checkpoint_dir = play_log_dir if resume_path else None

    from isaaclab_nav_task.navigation.config.g1.locomotion_profiles import (
        apply_g1_locomotion_profile, resolve_g1_locomotion_profile,
        apply_g1_loco_latent, resolve_g1_loco_latent,
    )
    locomotion_profile = resolve_g1_locomotion_profile(args_cli.g1_locomotion, resume_path)
    if args_cli.interactive_goal and locomotion_profile != "waist":
        raise ValueError("--interactive_goal currently requires the waist locomotion profile.")
    if args_cli.waist_camera:
        from isaaclab_nav_task.navigation.config.g1.waist_camera_profile import add_navigation_waist_camera
        add_navigation_waist_camera(env_cfg, evaluation=True)
    apply_g1_locomotion_profile(env_cfg, locomotion_profile, evaluation=True)
    if hasattr(env_cfg, "use_low_level_depth_latent"):
        use_loco_latent = resolve_g1_loco_latent(args_cli.loco_latent, resume_path)
        apply_g1_loco_latent(env_cfg, use_loco_latent)
        print(f"[G1] NAV low-level depth latent: {'on (legacy)' if use_loco_latent else 'off'}")

    if (args_cli.terrain != "legacy" or args_cli.preview_route != "all" or args_cli.terrain_overview
            or args_cli.preview_stair_sides != "default"):
        from isaaclab_nav_task.navigation.config.g1.terrain_profiles import apply_g1_terrain_profile
        apply_g1_terrain_profile(
            env_cfg, args_cli.terrain, route=args_cli.preview_route, overview=args_cli.terrain_overview,
            stair_sides=args_cli.preview_stair_sides, evaluation=True,
        )

    if args_cli.terrain in ("room", "room_low_obstacles", "room_low_obstacles_v2", "room_avoidance", "room_avoidance_deploy", "room_avoidance_lowstep_focus", "room_avoidance_lowstep_focus_soft", "room_avoidance_simple7"):
        env_cfg.commands.robot_goal.room_eval_task = args_cli.room_eval_task

    from isaaclab_nav_task.navigation.config.g1.simple_navigation_relaxed_profile import (
        apply_simple_navigation_relaxed_profile, checkpoint_uses_relaxed_profile,
    )
    relaxed = args_cli.simple7_relaxed or checkpoint_uses_relaxed_profile(resume_path)
    if relaxed:
        if args_cli.terrain != "room_avoidance_simple7":
            raise ValueError("A relaxed checkpoint requires --terrain room_avoidance_simple7")
        apply_simple_navigation_relaxed_profile(env_cfg)
    if args_cli.dual_camera:
        from isaaclab_nav_task.navigation.config.g1.dual_camera_profile import apply_dual_camera_profile
        apply_dual_camera_profile(env_cfg, agent_cfg)
    from isaaclab_nav_task.navigation.config.g1.arm_observation_profile import (
        apply_arm_observation_profile, checkpoint_uses_arm_observations,
    )
    if args_cli.arm_observations or checkpoint_uses_arm_observations(resume_path):
        apply_arm_observation_profile(env_cfg, agent_cfg)
    from isaaclab_nav_task.navigation.config.g1.guided_profile import (
        apply_guided_profile, checkpoint_uses_guided_navigation, configure_arm_sweep, resolve_arm_sweep,
        checkpoint_uses_path_recovery, configure_path_recovery,
    )
    guided = checkpoint_uses_guided_navigation(resume_path)
    if guided:
        apply_guided_profile(env_cfg, agent_cfg)
    sweep, guard = resolve_arm_sweep(resume_path, enabled=args_cli.arm_sweep, guard=args_cli.arm_guard)
    if sweep or args_cli.arm_diagnostics:
        import tempfile
        configure_arm_sweep(env_cfg, enabled=sweep, guard=guard)
        if checkpoint_uses_path_recovery(resume_path):
            configure_path_recovery(env_cfg)
        os.makedirs(log_root_path, exist_ok=True)
        play_log_dir = tempfile.mkdtemp(prefix='arm_play_', dir=log_root_path)
        env_cfg.log_dir = play_log_dir
        env_cfg.arm_episode_jsonl = True
        print(f'[G1] PLAY arm diagnostics: {play_log_dir}', flush=True)
    from isaaclab_nav_task.navigation.config.g1.collision_failure_profile import restore_collision_failure_profile
    restore_collision_failure_profile(env_cfg, resume_path)
    if args_cli.goal_yaw_probability is not None:
        env_cfg.commands.robot_goal.simple7_goal_yaw_probability = args_cli.goal_yaw_probability
    from isaaclab_nav_task.navigation.config.g1.collision_free_arrival_profile import (
        apply_collision_free_arrival_profile, restore_collision_free_arrival_profile,
    )
    if args_cli.collision_free_arrival:
        apply_collision_free_arrival_profile(env_cfg)
    else:
        restore_collision_free_arrival_profile(env_cfg, resume_path)
    if args_cli.goal_radius is not None:
        # PLAY freezes the distance curriculum, so the goal radius stays at this value.
        env_cfg.commands.robot_goal.initial_goal_radius = args_cli.goal_radius
        env_cfg.commands.robot_goal.max_goal_radius = args_cli.goal_radius

    # Create the environment.
    env = gym.make(args_cli.task, cfg=env_cfg, render_mode="rgb_array" if args_cli.video else None)

    if args_cli.video:
        video_kwargs = {
            "video_folder": os.path.join(play_log_dir, "videos", "play"),
            "step_trigger": lambda step: step == 0,
            "video_length": args_cli.video_length,
            "disable_logger": True,
        }
        env = gym.wrappers.RecordVideo(env, **video_kwargs)

    # Isaac Lab 2.3.2 exposes observations as a TensorDict through this wrapper.
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)

    if args_cli.zero_actions:
        policy = None
        policy_reset = None
        print("[INFO] Running with zero actions. No high-level checkpoint will be loaded.")
    else:
        # Create runner
        if agent_cfg.class_name != "OnPolicyRunner":
            raise ValueError(f"Unsupported RSL-RL runner class: {agent_cfg.class_name}")
        runner_type = OnPolicyRunner
        if guided:
            from isaaclab_nav_task.navigation.training_metrics import GuidedNavigationRunner
            runner_type = GuidedNavigationRunner
        runner = runner_type(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)

        # Native RSL-RL 3.1 exposes the deployable module as alg.policy.
        load_checkpoint(runner, resume_path, actor_only=args_cli.actor_only_checkpoint, dual_camera=args_cli.dual_camera)

        # Export JIT if requested
        if args_cli.export_jit:
            export_policy_jit(runner, resume_path)

        # Export ONNX if requested
        if args_cli.export_onnx:
            export_policy_onnx(runner, resume_path)

        # Obtain policy for inference
        policy = runner.get_inference_policy(device=env.unwrapped.device)
        policy_reset = runner.get_policy_reset(device=env.unwrapped.device)

    # The wrapper has already reset the environment during construction.
    print("[PLAY] Preparing initial observations...", flush=True)
    obs = env.get_observations()
    print("[PLAY] Initial observations ready.", flush=True)
    depth_viewer = None
    if args_cli.show_depth:
        depth_viewer = DepthImageViewer(
            env,
            sensor_name=args_cli.depth_sensor,
            depth_key=args_cli.depth_key,
            env_idx=args_cli.depth_env_idx,
            scale=args_cli.depth_window_scale,
            vmin=args_cli.depth_vmin,
            vmax=args_cli.depth_vmax,
            display_mode=args_cli.depth_display_mode,
            near_white=not args_cli.depth_far_white,
        )
    waist_depth_viewer = None
    if args_cli.show_waist_depth:
        try:
            waist_depth_viewer = DepthImageViewer(
                env, sensor_name="waist_depth_camera", depth_key="distance_to_image_plane",
                env_idx=args_cli.depth_env_idx, scale=args_cli.depth_window_scale,
                vmin=0.2, vmax=2.0, display_mode="network_input",
                near_white=not args_cli.depth_far_white,
            )
            if depth_viewer is not None:
                depth_viewer._window.move(20, 60)
            waist_depth_viewer._window.move(820, 60)
        except BaseException:
            if waist_depth_viewer is not None:
                waist_depth_viewer.close()
            if depth_viewer is not None:
                depth_viewer.close()
            env.close()
            raise
    camera_frame_viewer = None
    if args_cli.show_camera_frame:
        camera_frame_viewer = CameraFrameViewer(
            env,
            sensor_name=args_cli.camera_frame_sensor,
            env_idx=args_cli.camera_frame_env_idx,
            scale=args_cli.camera_frame_scale,
        )
    waypoint_viewer = None
    if args_cli.show_waypoints:
        waypoint_viewer = PlannerWaypointViewer(
            env,
            command_name="robot_goal",
            marker_radius=args_cli.waypoint_marker_radius,
            z_offset=args_cli.waypoint_z_offset,
        )
        waypoint_viewer.update()

    interactive_control = None
    if args_cli.interactive_goal:
        from interactive_goal import InteractiveGoalMarker
        from interactive_goal_control import InteractiveGoalControl

        command = env.unwrapped.command_manager.get_term("robot_goal")
        marker = InteractiveGoalMarker(tuple(command.goal_position_world[0].detach().cpu().tolist()))
        try:
            interactive_control = InteractiveGoalControl(env, marker, policy_reset)
        except Exception:
            marker.close()
            raise

    timestep = 0
    # Simulate environment
    completed_episodes = 0
    successes = 0
    episode_rewards = torch.zeros(env.num_envs, device=env.unwrapped.device)
    episode_lengths = torch.zeros(env.num_envs, device=env.unwrapped.device)
    completed_rewards = []
    completed_lengths = []
    termination_counts: dict[str, int] = {}
    target_episodes = max(0, args_cli.episodes)
    legacy_goal_successes = 0
    collision_free_goal_successes = 0
    per_task = {}
    episodes_with_leg_contact = 0
    contact_steps = 0
    min_low_clearance = None
    low_diagnostics_enabled = target_episodes > 0 and args_cli.terrain in ("room_low_obstacles", "room_low_obstacles_v2", "room_avoidance", "room_avoidance_deploy", "room_avoidance_lowstep_focus", "room_avoidance_lowstep_focus_soft", "room_avoidance_simple7")
    geometry_diagnostics_enabled = target_episodes > 0 and args_cli.terrain in ("room_low_obstacles_v2", "room_avoidance", "room_avoidance_deploy", "room_avoidance_lowstep_focus", "room_avoidance_lowstep_focus_soft", "room_avoidance_simple7")
    avoidance_criteria = (avoidance_evaluation_criteria(env_cfg)
                          if args_cli.terrain in ("room_avoidance", "room_avoidance_deploy", "room_avoidance_lowstep_focus", "room_avoidance_lowstep_focus_soft", "room_avoidance_simple7") else None)
    all_low_diagnostics_enabled = geometry_diagnostics_enabled and bool(
        getattr(env_cfg, "room_avoidance_forbid_all_low", False))
    episode_leg_contacts = (torch.zeros(env.num_envs, dtype=torch.bool, device=env.unwrapped.device)
                            if low_diagnostics_enabled else None)
    episode_contact_steps = (torch.zeros(env.num_envs, dtype=torch.long, device=env.unwrapped.device)
                             if low_diagnostics_enabled else None)
    episode_min_clearance = (torch.full((env.num_envs,), float("inf"), device=env.unwrapped.device)
                             if low_diagnostics_enabled else None)
    if geometry_diagnostics_enabled:
        episode_geometry_violations = torch.zeros(env.num_envs, dtype=torch.bool, device=env.unwrapped.device)
        episode_target_bypass_violations = torch.zeros_like(episode_geometry_violations)
        episode_min_body_clearance = torch.full((env.num_envs,), float("inf"), device=env.unwrapped.device)
        episode_min_foot_clearance = torch.full_like(episode_min_body_clearance, float("inf"))
        episodes_with_geometry_violation = 0
        geometry_safe_goal_successes = 0
        episodes_with_target_bypass_violation = 0
        min_body_clearance = None
        min_foot_clearance = None
        if all_low_diagnostics_enabled:
            episode_all_low_bypass_violations = torch.zeros_like(episode_geometry_violations)
            episodes_with_all_low_bypass_violation = 0
    if low_diagnostics_enabled:
        if geometry_diagnostics_enabled:
            from isaaclab_nav_task.navigation.mdp.navigation.room_low_obstacle_rewards_v2 import (
                room_low_obstacle_v2_cached_diagnostics as room_low_obstacle_cached_diagnostics,
            )
        else:
            from isaaclab_nav_task.navigation.mdp.navigation.room_low_obstacle_rewards import (
                room_low_obstacle_cached_diagnostics,
            )
    episodes_stream = None
    if args_cli.episodes_jsonl:
        episodes_path = os.path.abspath(args_cli.episodes_jsonl)
        os.makedirs(os.path.dirname(episodes_path), exist_ok=True)
        episodes_stream = open(episodes_path, "w", encoding="utf-8")
    policy_steps = 0
    next_progress_report = 0.0
    print(f"[PLAY] Starting {'headless' if args_cli.headless else 'GUI'} playback; "
          f"envs={env.num_envs}, episodes={target_episodes or 'unlimited'}. "
          "Progress reports every 5 seconds. In GUI, check timeline Play and FULL_RENDERING if the viewport is still.",
          flush=True)
    try:
        while simulation_app.is_running() and (target_episodes == 0 or completed_episodes < target_episodes):
            if not env.unwrapped.sim.is_playing():
                if env.unwrapped.sim.is_stopped():
                    print("[PLAY] Simulation timeline stopped.", flush=True)
                    break
                if time.monotonic() >= next_progress_report:
                    print("[PLAY] Simulation paused: click the timeline Play button to resume.", flush=True)
                    next_progress_report = time.monotonic() + 5.0
                env.unwrapped.sim.render()
                continue
            with torch.inference_mode():
                # Run policy
                run_policy = interactive_control is None or interactive_control.before_step()
                if args_cli.zero_actions or not run_policy:
                    actions = torch.zeros((env.num_envs, env.num_actions), device=env.unwrapped.device)
                else:
                    actions = policy(obs)
                # Step environment and reset recurrent state in the same inference context
                # that created the SRU hidden state.
                # Automatic reset replaces active_routes inside env.step.
                # Associate terminal feedback with the pre-step episode instead.
                evaluation_routes = None
                if target_episodes > 0:
                    command = env.unwrapped.command_manager.get_term("robot_goal")
                    sampler = getattr(command, "_position_sampler", None)
                    active = getattr(sampler, "active_routes", {})
                    evaluation_routes = {env_id: dict(route) for env_id, route in active.items()}
                obs, rewards, dones, _ = env.step(actions)
                if low_diagnostics_enabled:
                    diagnostics = room_low_obstacle_cached_diagnostics(env.unwrapped)
                    if diagnostics is None:
                        raise RuntimeError("No pre-reset low-obstacle reward snapshot for this evaluation step.")
                    episode_leg_contacts |= diagnostics["leg_collision"]
                    episode_contact_steps += diagnostics["leg_collision"].long()
                    episode_min_clearance.copy_(torch.minimum(
                        episode_min_clearance, diagnostics["root_low_obstacle_distance"],
                    ))
                    if geometry_diagnostics_enabled:
                        # The reward snapshot precedes automatic reset. Keep
                        # independent accumulators for each evaluated episode.
                        episode_geometry_violations |= (diagnostics["geometry_violation"]
                                                        | diagnostics["episode_geometry_violation"])
                        episode_target_bypass_violations |= diagnostics["target_bypass_violation"]
                        if all_low_diagnostics_enabled:
                            episode_all_low_bypass_violations |= diagnostics["all_low_bypass_violation"]
                        episode_min_body_clearance.copy_(torch.minimum(
                            episode_min_body_clearance, diagnostics["body_low_clearance_m"],
                        ))
                        episode_min_foot_clearance.copy_(torch.minimum(
                            episode_min_foot_clearance, diagnostics["foot_low_clearance_m"],
                        ))
                dones_bool = dones.bool()
                if policy_reset is not None:
                    policy_reset(dones)
                if interactive_control is not None:
                    interactive_control.after_step(dones_bool)

            episode_rewards += rewards
            episode_lengths += 1
            if target_episodes > 0 and torch.any(dones_bool):
                termination_manager = env.unwrapped.termination_manager
                success_flags = termination_manager.get_term("early_termination").bool()
                active_terminations = {
                    name: termination_manager.get_term(name).bool() for name in termination_manager.active_terms
                }
                for env_id in dones_bool.nonzero(as_tuple=False).flatten().tolist():
                    if completed_episodes >= target_episodes:
                        break
                    completed_episodes += 1
                    flags = {name: bool(value[env_id].item()) for name, value in active_terminations.items()}
                    legacy_goal = bool(success_flags[env_id].item())
                    strict_goal = legacy_goal and not any(value for name, value in flags.items()
                                                          if name != "early_termination")
                    leg_contact = bool(episode_leg_contacts[env_id].item()) if low_diagnostics_enabled else None
                    episode_contacts = int(episode_contact_steps[env_id].item()) if low_diagnostics_enabled else None
                    clearance = float(episode_min_clearance[env_id].item()) if low_diagnostics_enabled else None
                    if clearance is not None and not math.isfinite(clearance):
                        clearance = None
                    collision_free_goal = strict_goal and not leg_contact if low_diagnostics_enabled else None
                    if geometry_diagnostics_enabled:
                        geometry_violation = bool(episode_geometry_violations[env_id].item())
                        target_bypass_violation = bool(episode_target_bypass_violations[env_id].item())
                        geometry_safe_goal = strict_goal and not geometry_violation and not leg_contact
                        if all_low_diagnostics_enabled:
                            all_low_bypass_violation = bool(episode_all_low_bypass_violations[env_id].item())
                            geometry_safe_goal = geometry_safe_goal and not all_low_bypass_violation
                        body_clearance = float(episode_min_body_clearance[env_id].item())
                        foot_clearance = float(episode_min_foot_clearance[env_id].item())
                        if not math.isfinite(body_clearance):
                            body_clearance = None
                        if not math.isfinite(foot_clearance):
                            foot_clearance = None
                    successes += int(strict_goal)
                    legacy_goal_successes += int(legacy_goal)
                    collision_free_goal_successes += int(bool(collision_free_goal))
                    reward = float(episode_rewards[env_id].item())
                    length = int(episode_lengths[env_id].item())
                    completed_rewards.append(reward)
                    completed_lengths.append(length)
                    route = (evaluation_routes or {}).get(env_id, {})
                    task_type = "ground" if route.get("task") == "random" else route.get("task", "unspecified")
                    category = task_type if task_type in ("ground", "unspecified") else route.get("name", task_type)
                    group = per_task.setdefault(category, dict(episodes=0, successes=0, legacy_goal_successes=0,
                        collision_free_goal_successes=0 if low_diagnostics_enabled else None,
                        episodes_with_leg_contact=0 if low_diagnostics_enabled else None,
                        contact_steps=0 if low_diagnostics_enabled else None, min_low_clearance_m=None,
                        termination_counts={}))
                    if geometry_diagnostics_enabled and "geometry_safe_goal_successes" not in group:
                        group.update(episodes_with_geometry_violation=0, geometry_safe_goal_successes=0,
                                     episodes_with_target_bypass_violation=0,
                                     min_body_clearance_m=None, min_foot_clearance_m=None)
                    if all_low_diagnostics_enabled and "episodes_with_all_low_bypass_violation" not in group:
                        group["episodes_with_all_low_bypass_violation"] = 0
                    group["episodes"] += 1
                    group["successes"] += int(strict_goal)
                    group["legacy_goal_successes"] += int(legacy_goal)
                    if low_diagnostics_enabled:
                        episodes_with_leg_contact += int(leg_contact)
                        contact_steps += episode_contacts
                        group["episodes_with_leg_contact"] += int(leg_contact)
                        group["contact_steps"] += episode_contacts
                        group["collision_free_goal_successes"] += int(collision_free_goal)
                        if clearance is not None:
                            min_low_clearance = clearance if min_low_clearance is None else min(min_low_clearance, clearance)
                            group["min_low_clearance_m"] = (clearance if group["min_low_clearance_m"] is None
                                                            else min(group["min_low_clearance_m"], clearance))
                    if geometry_diagnostics_enabled:
                        episodes_with_geometry_violation += int(geometry_violation)
                        geometry_safe_goal_successes += int(geometry_safe_goal)
                        episodes_with_target_bypass_violation += int(target_bypass_violation)
                        group["episodes_with_geometry_violation"] += int(geometry_violation)
                        group["geometry_safe_goal_successes"] += int(geometry_safe_goal)
                        group["episodes_with_target_bypass_violation"] += int(target_bypass_violation)
                        if all_low_diagnostics_enabled:
                            episodes_with_all_low_bypass_violation += int(all_low_bypass_violation)
                            group["episodes_with_all_low_bypass_violation"] += int(all_low_bypass_violation)
                        if body_clearance is not None:
                            min_body_clearance = (body_clearance if min_body_clearance is None
                                                  else min(min_body_clearance, body_clearance))
                            group["min_body_clearance_m"] = (body_clearance if group["min_body_clearance_m"] is None
                                                             else min(group["min_body_clearance_m"], body_clearance))
                        if foot_clearance is not None:
                            min_foot_clearance = (foot_clearance if min_foot_clearance is None
                                                  else min(min_foot_clearance, foot_clearance))
                            group["min_foot_clearance_m"] = (foot_clearance if group["min_foot_clearance_m"] is None
                                                             else min(group["min_foot_clearance_m"], foot_clearance))
                    for name, value in flags.items():
                        if value:
                            termination_counts[name] = termination_counts.get(name, 0) + 1
                            group["termination_counts"][name] = group["termination_counts"].get(name, 0) + 1
                    if episodes_stream is not None:
                        record = dict(episode=completed_episodes, env_id=env_id, task=task_type,
                                      route=route.get("name"), obstacle_id=route.get("obstacle_id"),
                                      bypass_side=route.get("bypass_side"), direction=route.get("direction"),
                                      termination_flags=flags, legacy_goal_success=legacy_goal,
                                      strict_goal_success=strict_goal, collision_free_goal_success=collision_free_goal,
                                      leg_contact=leg_contact, contact_steps=episode_contacts,
                                      min_low_clearance_m=clearance, reward=reward, length=length)
                        if args_cli.terrain in ("room_avoidance", "room_avoidance_deploy", "room_avoidance_lowstep_focus", "room_avoidance_lowstep_focus_soft", "room_avoidance_simple7"):
                            record.update(obstacle_kind=route.get("obstacle_kind"),
                                          curriculum_stage=route.get("curriculum_stage"),
                                          task_sample_index=route.get("task_sample_index"))
                            record.update(avoidance_criteria)
                        if geometry_diagnostics_enabled:
                            record.update(geometry_violation=geometry_violation,
                                          geometry_safe_goal_success=geometry_safe_goal,
                                          min_body_clearance_m=body_clearance,
                                          min_foot_clearance_m=foot_clearance,
                                          target_bypass_violation=target_bypass_violation)
                            if all_low_diagnostics_enabled:
                                record["all_low_bypass_violation"] = all_low_bypass_violation
                        episodes_stream.write(json.dumps(record, ensure_ascii=False) + "\n")
                        episodes_stream.flush()

            episode_rewards[dones_bool] = 0
            episode_lengths[dones_bool] = 0
            if low_diagnostics_enabled:
                episode_leg_contacts[dones_bool] = False
                episode_contact_steps[dones_bool] = 0
                episode_min_clearance[dones_bool] = float("inf")
            if geometry_diagnostics_enabled:
                episode_geometry_violations[dones_bool] = False
                episode_target_bypass_violations[dones_bool] = False
                episode_min_body_clearance[dones_bool] = float("inf")
                episode_min_foot_clearance[dones_bool] = float("inf")
                if all_low_diagnostics_enabled:
                    episode_all_low_bypass_violations[dones_bool] = False
            policy_steps += 1
            if time.monotonic() >= next_progress_report:
                robot = env.unwrapped.scene["robot"]
                velocity_term = env.unwrapped.action_manager._terms.get("velocity_command")
                command_si = getattr(velocity_term, "processed_actions", None)
                goal_term = env.unwrapped.command_manager._terms.get("robot_goal")
                state = {
                    "policy_steps": policy_steps,
                    "sim_time_s": round(policy_steps * env.unwrapped.step_dt, 2),
                    "episodes": completed_episodes if target_episodes else None,
                    "target_episodes": target_episodes or None,
                    "env0_speed_mps": round(float(robot.data.root_lin_vel_w[0, :2].norm().item()), 3),
                    "env0_xy": [round(v, 3) for v in robot.data.root_pos_w[0, :2].detach().cpu().tolist()],
                    "env0_command_si": None if command_si is None else [round(v, 3) for v in command_si[0].detach().cpu().tolist()],
                    "playing": env.unwrapped.sim.is_playing(),
                    "render_mode": env.unwrapped.sim.render_mode.name,
                }
                if goal_term is not None:
                    state["env0_goal_distance_m"] = round(float((goal_term.goal_position_world[0, :2]
                        - robot.data.root_pos_w[0, :2]).norm().item()), 3)
                print("[PLAY] " + json.dumps(state), flush=True)
                next_progress_report = time.monotonic() + 5.0
            if waypoint_viewer is not None:
                waypoint_viewer.update()
            if camera_frame_viewer is not None:
                camera_frame_viewer.update()
            if depth_viewer is not None and not depth_viewer.update():
                break
            if waist_depth_viewer is not None and not waist_depth_viewer.update():
                break
            if args_cli.video:
                timestep += 1
                if timestep >= args_cli.video_length:
                    break
    finally:
        if episodes_stream is not None:
            episodes_stream.close()
        try:
            if interactive_control is not None:
                interactive_control.close()
            if depth_viewer is not None:
                depth_viewer.close()
            if waist_depth_viewer is not None:
                waist_depth_viewer.close()
        finally:
            try:
                # Native close() removes the managers. Keep pure sampler data
                # before shutdown so bounded avoidance evaluations can publish
                # their JSON afterwards without touching a closed environment.
                if target_episodes > 0 and args_cli.terrain in ("room_avoidance", "room_avoidance_deploy", "room_avoidance_lowstep_focus", "room_avoidance_lowstep_focus_soft", "room_avoidance_simple7"):
                    sampled_tasks_snapshot = env.unwrapped.command_manager.get_term(
                        "robot_goal")._position_sampler.summary()
                    if args_cli.terrain == 'room_avoidance_simple7':
                        contract_cfg = env.unwrapped.action_manager.get_term('velocity_command').simple_navigation_controller.config
            finally:
                env.unwrapped.command_manager.set_debug_vis(False)
                env.close()

    if target_episodes > 0:
        ci_low, ci_high = wilson_interval(successes, completed_episodes)
        for group in per_task.values():
            count = max(group["episodes"], 1)
            group["success_rate"] = group["successes"] / count
            group["legacy_goal_success_rate"] = group["legacy_goal_successes"] / count
            group["collision_free_goal_success_rate"] = (group["collision_free_goal_successes"] / count
                                                         if low_diagnostics_enabled else None)
            if geometry_diagnostics_enabled:
                group["geometry_violation_rate"] = group["episodes_with_geometry_violation"] / count
                group["geometry_safe_goal_success_rate"] = group["geometry_safe_goal_successes"] / count
                group["target_bypass_violation_rate"] = group["episodes_with_target_bypass_violation"] / count
                if all_low_diagnostics_enabled:
                    group["all_low_bypass_violation_rate"] = group["episodes_with_all_low_bypass_violation"] / count
        metrics = {
            "success_definition": "goal termination active and no other termination active; does not verify physical stair crossing",
            "legacy_goal_successes": legacy_goal_successes,
            "legacy_goal_success_rate": legacy_goal_successes / max(completed_episodes, 1),
            "collision_free_goal_successes": collision_free_goal_successes if low_diagnostics_enabled else None,
            "collision_free_goal_success_rate": (collision_free_goal_successes / max(completed_episodes, 1)
                                                   if low_diagnostics_enabled else None),
            "episodes_with_leg_contact": episodes_with_leg_contact if low_diagnostics_enabled else None,
            "contact_steps": contact_steps if low_diagnostics_enabled else None,
            "min_low_clearance_m": min_low_clearance,
            "low_obstacle_diagnostics_available": low_diagnostics_enabled,
            "leg_collision_definition": "non-foot leg force plus nearby low-obstacle geometry; geometric attribution, not exact contact-pair ground truth",
            "per_task": per_task,
            "room_eval_task": args_cli.room_eval_task,
            "episodes_jsonl": os.path.abspath(args_cli.episodes_jsonl) if args_cli.episodes_jsonl else None,
            "episodes": completed_episodes,
            "successes": successes,
            "success_rate": successes / max(completed_episodes, 1),
            "success_rate_wilson_95": [ci_low, ci_high],
            "mean_episode_reward": sum(completed_rewards) / max(len(completed_rewards), 1),
            "mean_episode_length": sum(completed_lengths) / max(len(completed_lengths), 1),
            "termination_counts": termination_counts,
            "checkpoint": None if args_cli.zero_actions else os.path.abspath(resume_path),
            "g1_locomotion": locomotion_profile,
            "use_low_level_depth_latent": getattr(env_cfg, "use_low_level_depth_latent", False),
            "terrain": args_cli.terrain,
            "preview_route": args_cli.preview_route,
            "preview_stair_sides": args_cli.preview_stair_sides,
            "task": args_cli.task,
            "seed": seed,
            "goal_radius": args_cli.goal_radius,
        }
        if args_cli.terrain in ("room_avoidance", "room_avoidance_deploy", "room_avoidance_lowstep_focus", "room_avoidance_lowstep_focus_soft", "room_avoidance_simple7"):
            metrics.update(avoidance_only=True, evaluation_curriculum_stage=int(env_cfg.commands.robot_goal.room_curriculum_stage),
                sampled_tasks=sampled_tasks_snapshot)
            metrics.update(avoidance_criteria)
        if args_cli.terrain == "room_avoidance_simple7":
            metrics.update(simple_navigation_enabled=True, maximum_planar_command_mps=.8,
                final_yaw_optional=True, goal_yaw_probability=env_cfg.commands.robot_goal.simple7_goal_yaw_probability,
                final_yaw_tolerance_degrees=math.degrees(contract_cfg.yaw_tolerance),
                final_yaw_required=contract_cfg.final_yaw_required,
                simple_navigation_relaxed=bool(getattr(env_cfg,"simple_navigation_relaxed",False)),
                goal_radius_m=contract_cfg.goal_radius, settle_time_s=contract_cfg.settle_time)
        if geometry_diagnostics_enabled:
            metrics.update(
                geometry_diagnostics_available=True,
                geometry_safe_goal_definition="strict goal success, no low-obstacle geometry violation during the episode and no attributed non-foot leg contact",
                episodes_with_geometry_violation=episodes_with_geometry_violation,
                geometry_violation_rate=episodes_with_geometry_violation / max(completed_episodes, 1),
                geometry_safe_goal_successes=geometry_safe_goal_successes,
                geometry_safe_goal_success_rate=geometry_safe_goal_successes / max(completed_episodes, 1),
                episodes_with_target_bypass_violation=episodes_with_target_bypass_violation,
                target_bypass_violation_rate=episodes_with_target_bypass_violation / max(completed_episodes, 1),
                min_body_clearance_m=min_body_clearance,
                min_foot_clearance_m=min_foot_clearance,
            )
            if all_low_diagnostics_enabled:
                metrics.update(
                    episodes_with_all_low_bypass_violation=episodes_with_all_low_bypass_violation,
                    all_low_bypass_violation_rate=episodes_with_all_low_bypass_violation / max(completed_episodes, 1),
                    all_low_bypass_definition="root XY reserve against every scene obstacle prism within the configured low-height limit plus all explicitly designated bypass assembly pieces regardless of height, not only the sampled target; conservative proxy, not contact-pair truth",
                )
        print("[EVAL] " + json.dumps(metrics, indent=2, sort_keys=True), flush=True)
        if args_cli.metrics_json:
            metrics_path = os.path.abspath(args_cli.metrics_json)
            os.makedirs(os.path.dirname(metrics_path), exist_ok=True)
            with open(metrics_path, "w", encoding="utf-8") as stream:
                json.dump(metrics, stream, indent=2, sort_keys=True)
            print(f"[INFO] Evaluation metrics written to: {metrics_path}", flush=True)

if __name__ == "__main__":
    try:
        main()
    except BaseException:
        # Kit shutdown can terminate Python before an uncaught exception prints.
        # Emit it before closing so initialization failures remain visible.
        import traceback
        traceback.print_exc()
        import sys
        sys.stderr.flush()
        raise
    finally:
        simulation_app.close()
