#!/usr/bin/env python3
# Copyright (c) 2022-2025, Fan Yang and Per Frivik, ETH Zurich.
# All rights reserved.
#
# SPDX-License-Identifier: MIT

"""Train a navigation policy using RSL-RL (PPO/MDPO algorithms).

Usage:
    python scripts/train.py --task <task_name> --num_envs <num> [options]

Arguments:
    --task               Task name (required)
    --num_envs           Number of parallel environments
    --seed               Random seed
    --max_iterations     Training iterations
    --run_name           Custom run name for logging
    --video              Enable video recording
    --video_length       Video length in steps (default: 200)
    --video_interval     Recording interval in steps (default: 2000)

Examples:
    python scripts/train.py --task Isaac-Nav-PPO-G1-v0 --headless
    python scripts/train.py --task Isaac-Nav-PPO-G1-v0 --video --seed 42

The current G1 task prepares the simple navigation rewards, a frozen flat controller,
actor2573, random NAV initialization and SRU's default PPO learning rate.
The pinned DD gait export is verified before simulation starts.
An explicit --terrain selects an older profile when reproducing an old run.

Logs saved to: logs/rsl_rl/<experiment_name>/<timestamp>/
"""

from __future__ import annotations

import argparse
import math

from isaaclab.app import AppLauncher

# Add argparse arguments
parser = argparse.ArgumentParser(description="Train a navigation policy with RSL-RL.")
parser.add_argument("--video", action="store_true", default=False, help="Record videos during training.")
parser.add_argument("--video_length", type=int, default=200, help="Length of the recorded video (in steps).")
parser.add_argument("--video_interval", type=int, default=2000, help="Interval between video recordings (in steps).")
parser.add_argument("--num_envs", type=int, default=None, help="Number of environments to simulate.")
parser.add_argument("--task", type=str, default=None, help="Name of the task.")
parser.add_argument("--g1_locomotion", choices=("legacy", "waist", "flat", "dd_gait"), default=None,
                    help="Frozen controller; simple7 defaults to DD gait model34500, old profiles to legacy.")
parser.add_argument("--loco_latent", choices=("off", "on"), default="off",
                    help="Include the frozen locomotion encoder's 32-D features in NAV (default: off).")
parser.add_argument("--waist_camera", action="store_true",
                    help="Add the existing waist D435 sensor only; does not enable dual-camera policy training.")
parser.add_argument("--arm_observations", action="store_true",
                    help="Add NAV arm40 observations and a separate arm encoder; keep DD gait frozen.")
parser.add_argument("--dual_camera", action="store_true",
                    help="Train SRU navigation with head D435i plus waist D435 observations.")
parser.add_argument("--guided_nav", action="store_true",
                    help="Use the 5194-D route-aware G1 actor and predictive contact head.")
parser.add_argument('--arm_sweep', action='store_true', help='Filter guided speeds against predicted arm sweeps.')
parser.add_argument('--arm_guard', action='store_true', help='Add braking and tracking margins; implies --arm_sweep.')
parser.add_argument('--path_recovery', action='store_true',
                    help='Align spawn to the path, retry guarded turns and penalize prolonged stalls.')
parser.add_argument('--arm_diagnostics', action='store_true', help='Record arm contact diagnostics alone.')
parser.add_argument("--simple7_relaxed", action="store_true",
                    help="Use the relaxed simple7 profile without a final-yaw requirement.")
parser.add_argument("--goal_yaw_probability", type=float, default=None,
                    help="simple7: fraction of goals with an optional final world-frame yaw (0..1).")
parser.add_argument("--terrain", choices=("legacy", "mixed_rough", "room", "room_low_obstacles", "room_low_obstacles_v2", "room_avoidance", "room_avoidance_deploy", "room_avoidance_lowstep_focus", "room_avoidance_lowstep_focus_soft", "room_avoidance_simple7"), default=None,
                    help="Current G1 defaults to room_avoidance_simple7; explicit old profiles remain available.")
parser.add_argument("--from_scratch", action="store_true", default=False,
                    help="Randomly initialize NAV and its optimizer; reject all checkpoint/resume options.")
parser.add_argument("--transfer_without_loco_latent", action="store_true",
                    help="Warm-start a 2573-D G1 policy from a 2605-D checkpoint; reset optimizer/iteration.")
parser.add_argument("--learning_rate", type=float, default=None,
                    help="Initial and maximum PPO learning rate for this run.")
parser.add_argument("--min_learning_rate", type=float, default=None,
                    help="Minimum PPO adaptive learning rate; must not exceed the initial/maximum rate.")
parser.add_argument("--reset_action_noise_std", type=float, default=None,
                    help="Reset fixed Gaussian action noise after model-only loading (within policy bounds).")
parser.add_argument("--min_action_noise_std", type=float, default=None,
                    help="Lower bound for fixed Gaussian action noise standard deviation.")
parser.add_argument("--max_action_noise_std", type=float, default=None,
                    help="Upper bound for fixed Gaussian action noise standard deviation.")
parser.add_argument("--save_interval", type=int, default=None, help="Checkpoint interval in learning iterations.")
parser.add_argument("--preflight_only", action="store_true",
                    help="Validate the low-step setup and run inference only; never call training or save a model.")
parser.add_argument("--seed", type=int, default=None, help="Seed used for the environment")
parser.add_argument("--max_iterations", type=int, default=None, help="RL Policy training iterations.")
parser.add_argument("--run_name", type=str, default=None, help="Name of the wandb run (appended to log directory).")
parser.add_argument("--resume", action="store_true", default=False, help="Resume training from a checkpoint.")
parser.add_argument(
    "--checkpoint",
    type=str,
    default=None,
    help="Explicit path to a checkpoint .pt to resume from (overrides --load_run/--load_checkpoint).",
)
parser.add_argument(
    "--load_run",
    type=str,
    default=None,
    help="Run directory (under the experiment) to resume from when --resume is set.",
)
parser.add_argument(
    "--load_model_only",
    action="store_true",
    default=False,
    help=(
        "Load model weights without optimizer state and restart the iteration counter at zero. "
        "Use this to PPO-fine-tune a distilled student checkpoint."
    ),
)

# Append AppLauncher cli args
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
from g1_training_defaults import apply_g1_training_defaults
try:
    apply_g1_training_defaults(args_cli)
except ValueError as error:
    parser.error(str(error))
if args_cli.dual_camera:
    if args_cli.terrain != "room_avoidance_simple7":
        parser.error("--dual_camera requires --terrain room_avoidance_simple7.")
    if not args_cli.simple7_relaxed:
        parser.error("--dual_camera requires --simple7_relaxed.")
    args_cli.waist_camera = True

if args_cli.path_recovery and not args_cli.arm_guard:
    parser.error('--path_recovery requires --arm_guard.')
if (args_cli.arm_sweep or args_cli.arm_guard or args_cli.arm_diagnostics) and not args_cli.guided_nav:
    parser.error('--arm_sweep, --arm_guard and --arm_diagnostics require --guided_nav.')
if args_cli.guided_nav and not (args_cli.arm_observations and args_cli.dual_camera
                                and args_cli.g1_locomotion == "dd_gait" and args_cli.loco_latent == "off"):
    parser.error("--guided_nav requires --dual_camera --arm_observations --g1_locomotion dd_gait --loco_latent off.")
if args_cli.arm_observations and not args_cli.dual_camera:
    parser.error("--arm_observations requires --dual_camera.")

if args_cli.goal_yaw_probability is not None:
    if args_cli.terrain != "room_avoidance_simple7" or not 0 <= args_cli.goal_yaw_probability <= 1:
        parser.error("--goal_yaw_probability requires simple7 and a finite value in [0,1].")
if args_cli.preflight_only and not (
        (args_cli.terrain.startswith("room_avoidance_lowstep_focus")
         or args_cli.terrain == "room_avoidance_simple7")
        and (args_cli.from_scratch or (args_cli.checkpoint and args_cli.load_model_only))):
    parser.error("--preflight_only requires a supported terrain and either --from_scratch or model-only loading.")
if args_cli.from_scratch:
    conflicts = [name for name in ("checkpoint", "load_run") if getattr(args_cli, name) is not None]
    conflicts.extend(name for name in ("resume", "load_model_only", "transfer_without_loco_latent")
                     if getattr(args_cli, name))
    # This script does not apply Hydra overrides, but reject checkpoint-looking
    # unknown options too: a scratch run must never silently ignore a requested load.
    for argument in hydra_args:
        key = argument.split("=", 1)[0].lstrip("+").removeprefix("--")
        if key in {"load_checkpoint", "agent.resume", "agent.load_run", "agent.load_checkpoint"}:
            conflicts.append(argument)
    if conflicts:
        parser.error("--from_scratch cannot be combined with checkpoint/resume options: "
                     + ", ".join(conflicts))
for name in ("learning_rate", "min_learning_rate", "reset_action_noise_std",
             "min_action_noise_std", "max_action_noise_std"):
    value = getattr(args_cli, name)
    if value is not None and (not math.isfinite(value) or value <= 0):
        parser.error(f"--{name} must be finite and positive.")
if (args_cli.learning_rate is not None and args_cli.min_learning_rate is not None
        and args_cli.min_learning_rate > args_cli.learning_rate):
    parser.error("--min_learning_rate must not exceed --learning_rate.")
if (args_cli.min_action_noise_std is not None and args_cli.max_action_noise_std is not None
        and args_cli.min_action_noise_std > args_cli.max_action_noise_std):
    parser.error("--min_action_noise_std must not exceed --max_action_noise_std.")
if (args_cli.reset_action_noise_std is not None
        and args_cli.min_action_noise_std is not None
        and args_cli.reset_action_noise_std < args_cli.min_action_noise_std):
    parser.error("--reset_action_noise_std must be at least --min_action_noise_std.")
if (args_cli.reset_action_noise_std is not None
        and args_cli.max_action_noise_std is not None
        and args_cli.reset_action_noise_std > args_cli.max_action_noise_std):
    parser.error("--reset_action_noise_std must not exceed --max_action_noise_std.")

if args_cli.g1_locomotion in ("flat", "dd_gait"):
    from g1_flat_locomotion import FlatLocomotionNotReady, require_flat_locomotion_ready
    try:
        require_flat_locomotion_ready()
    except FlatLocomotionNotReady as error:
        parser.error(str(error))

# always enable cameras to record video
if args_cli.video:
    args_cli.enable_cameras = True

# Launch simulation
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

# Import after launching simulation
import gymnasium as gym
import os
import torch
from datetime import datetime

from rsl_rl.runners import OnPolicyRunner

# Import Isaac Lab extensions
import isaaclab_tasks  # noqa: F401
import isaaclab_nav_task  # noqa: F401

from isaaclab.utils.dict import print_dict
from isaaclab.utils.io import dump_yaml
from isaaclab_tasks.utils import get_checkpoint_path
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry
from isaaclab_rl.rsl_rl import RslRlBaseRunnerCfg, RslRlVecEnvWrapper

# Set torch backends for better performance
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.deterministic = False
torch.backends.cudnn.benchmark = False


def main():
    """Train navigation policy with RSL-RL."""
    # Load the configurations from the registry
    env_cfg = load_cfg_from_registry(args_cli.task, "env_cfg_entry_point")
    agent_cfg: RslRlBaseRunnerCfg = load_cfg_from_registry(args_cli.task, "rsl_rl_cfg_entry_point")
    from isaaclab_nav_task.navigation.config.g1.locomotion_profiles import (
        apply_g1_locomotion_profile, apply_g1_loco_latent, validate_g1_loco_latent_checkpoint,
    )
    if args_cli.waist_camera:
        from isaaclab_nav_task.navigation.config.g1.waist_camera_profile import add_navigation_waist_camera
        add_navigation_waist_camera(env_cfg, evaluation=False)
    apply_g1_locomotion_profile(env_cfg, args_cli.g1_locomotion)
    apply_g1_loco_latent(env_cfg, args_cli.loco_latent == "on")

    # Override config from command line
    if args_cli.num_envs is not None:
        env_cfg.scene.num_envs = args_cli.num_envs
    if args_cli.seed is not None:
        agent_cfg.seed = args_cli.seed
    if args_cli.max_iterations is not None:
        agent_cfg.max_iterations = args_cli.max_iterations
    if args_cli.run_name is not None:
        agent_cfg.run_name = args_cli.run_name
    if args_cli.resume:
        agent_cfg.resume = True
    if args_cli.load_run is not None:
        agent_cfg.load_run = args_cli.load_run
    if args_cli.from_scratch:
        # Registry defaults may request a resume. The explicit fresh-run mode
        # wins even when the same task is reused after an earlier training run.
        agent_cfg.resume = False
        env_cfg.policy_initialization = {
            "mode": "random", "source_checkpoint": None,
            "seed": agent_cfg.seed, "optimizer_resumed": False,
            "navigation_iteration": 0,
        }
    if args_cli.device is not None:
        # Keep physics tensors, observations, and the learner on the device
        # selected through AppLauncher. Otherwise --device cuda:N would move
        # only the simulator while the runner remained on its config default.
        env_cfg.sim.device = args_cli.device
        agent_cfg.device = args_cli.device

    # Startup randomization reads the environment seed during construction.
    env_cfg.seed = agent_cfg.seed
    if args_cli.terrain != "legacy":
        from isaaclab_nav_task.navigation.config.g1.terrain_profiles import apply_g1_terrain_profile
        apply_g1_terrain_profile(env_cfg, args_cli.terrain)
    if args_cli.simple7_relaxed:
        from isaaclab_nav_task.navigation.config.g1.simple_navigation_relaxed_profile import apply_simple_navigation_relaxed_profile
        apply_simple_navigation_relaxed_profile(env_cfg)
    if args_cli.dual_camera:
        from isaaclab_nav_task.navigation.config.g1.dual_camera_profile import apply_dual_camera_profile
        apply_dual_camera_profile(env_cfg, agent_cfg)
    if args_cli.goal_yaw_probability is not None:
        env_cfg.commands.robot_goal.simple7_goal_yaw_probability = args_cli.goal_yaw_probability
    if args_cli.terrain == "room_avoidance_simple7":
        from isaaclab_nav_task.navigation.config.g1.collision_free_arrival_profile import apply_collision_free_arrival_profile
        apply_collision_free_arrival_profile(env_cfg)
    if args_cli.learning_rate is not None:
        agent_cfg.algorithm.learning_rate = args_cli.learning_rate
        agent_cfg.algorithm.max_learning_rate = args_cli.learning_rate
    if args_cli.min_learning_rate is not None:
        agent_cfg.algorithm.min_learning_rate = args_cli.min_learning_rate
    if args_cli.min_action_noise_std is not None:
        agent_cfg.policy.action_noise_min_std = args_cli.min_action_noise_std
    if args_cli.max_action_noise_std is not None:
        agent_cfg.policy.action_noise_max_std = args_cli.max_action_noise_std
    rates = (agent_cfg.algorithm.min_learning_rate, agent_cfg.algorithm.learning_rate,
             agent_cfg.algorithm.max_learning_rate)
    if not all(math.isfinite(value) and value > 0 for value in rates) or not rates[0] <= rates[1] <= rates[2]:
        raise ValueError("Require finite 0 < min_learning_rate <= learning_rate <= max_learning_rate; "
                         "set --min_learning_rate explicitly when lowering --learning_rate.")

    if args_cli.save_interval is not None:
        if args_cli.save_interval <= 0:
            raise ValueError("--save_interval must be positive.")
        agent_cfg.save_interval = args_cli.save_interval

    # Specify log directory
    log_root_path = os.path.join("logs", "rsl_rl", agent_cfg.experiment_name)
    log_root_path = os.path.abspath(log_root_path)
    print(f"[INFO] Logging experiment in directory: {log_root_path}")
    resume_path = None
    if args_cli.checkpoint is not None:
        resume_path = os.path.abspath(args_cli.checkpoint)
    elif agent_cfg.resume:
        resume_path = get_checkpoint_path(log_root_path, agent_cfg.load_run, agent_cfg.load_checkpoint)
    from isaaclab_nav_task.navigation.config.g1.arm_observation_profile import (
        apply_arm_observation_profile, checkpoint_uses_arm_observations,
    )
    use_arms = args_cli.arm_observations or checkpoint_uses_arm_observations(resume_path)
    if use_arms:
        apply_arm_observation_profile(env_cfg, agent_cfg)
    if args_cli.guided_nav or resume_path:
        from isaaclab_nav_task.navigation.config.g1.guided_profile import (
            apply_guided_profile, checkpoint_uses_guided_navigation, configure_arm_sweep, resolve_arm_sweep,
            checkpoint_uses_path_recovery, configure_path_recovery,
        )
        if resume_path and checkpoint_uses_guided_navigation(resume_path) != args_cli.guided_nav:
            raise ValueError("Guided NAV needs a 5194-D checkpoint and --guided_nav together, or --from_scratch.")
        if args_cli.guided_nav:
            apply_guided_profile(env_cfg, agent_cfg)
            sweep, guard = resolve_arm_sweep(resume_path, enabled=args_cli.arm_sweep, guard=args_cli.arm_guard)
            if sweep or args_cli.arm_diagnostics:
                configure_arm_sweep(env_cfg, enabled=sweep, guard=guard)
            if args_cli.path_recovery or checkpoint_uses_path_recovery(resume_path):
                configure_path_recovery(env_cfg, training=True)
    if args_cli.transfer_without_loco_latent:
        if resume_path is None or args_cli.loco_latent != "off":
            raise ValueError("--transfer_without_loco_latent requires a checkpoint and --loco_latent off.")
    else:
        validate_g1_loco_latent_checkpoint(env_cfg, resume_path)
    # Specify run directory based on timestamp
    log_dir = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    if agent_cfg.run_name:
        log_dir += f"_{agent_cfg.run_name}"
    log_dir = os.path.join(log_root_path, log_dir)

    # Make the run path available to environment-side exporters and diagnostics.
    env_cfg.log_dir = log_dir

    # Create the environment.
    env = gym.make(args_cli.task, cfg=env_cfg, render_mode="rgb_array" if args_cli.video else None)

    if args_cli.video:
        video_kwargs = {
            "video_folder": os.path.join(log_dir, "videos", "train"),
            "step_trigger": lambda step: step % args_cli.video_interval == 0,
            "video_length": args_cli.video_length,
            "disable_logger": True,
        }
        print("[INFO] Recording training videos.")
        print_dict(video_kwargs, nesting=4)
        env = gym.wrappers.RecordVideo(env, **video_kwargs)

    # Isaac Lab 2.3.2 wraps observations in a TensorDict for RSL-RL 3.1.
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)

    # Create runner
    if agent_cfg.class_name != "OnPolicyRunner":
        raise ValueError(f"Unsupported RSL-RL runner class: {agent_cfg.class_name}")
    if args_cli.from_scratch:
        # The environment uses the same seed above; seed NAV construction here
        # explicitly so its initialization is independent of scene RNG use.
        torch.manual_seed(agent_cfg.seed)
        print(f"[INFO] Fresh NAV initialization, seed={agent_cfg.seed}; no NAV checkpoint is loaded.")
    runner_type = OnPolicyRunner
    if getattr(env.unwrapped.cfg, "navigation_clean_metrics", False):
        from isaaclab_nav_task.navigation.training_metrics import NavigationOnPolicyRunner
        runner_type = NavigationOnPolicyRunner
        print("[INFO] Concise navigation metrics enabled; failure details: failure_stats.json")
    if args_cli.guided_nav:
        from isaaclab_nav_task.navigation.training_metrics import GuidedNavigationRunner
        runner_type = GuidedNavigationRunner
    runner = runner_type(env, agent_cfg.to_dict(), log_dir=log_dir, device=agent_cfg.device)
    if args_cli.from_scratch:
        runner.current_learning_iteration = 0
    # Write git state to log
    runner.add_git_repo_to_log(__file__)

    # Resume from a checkpoint if requested. An explicit --checkpoint path wins;
    # otherwise resolve the latest matching checkpoint inside the experiment.
    if resume_path is not None:
        print(f"[INFO] Loading checkpoint: {resume_path}")
        if args_cli.dual_camera:
            if use_arms:
                from scripts.arm_state_transfer import load_arm_aware_weights as load_navigation_weights
            else:
                from scripts.dual_camera_transfer import load_dual_camera_weights as load_navigation_weights
            env_cfg.policy_initialization = load_navigation_weights(runner.alg.policy, resume_path)
            if args_cli.load_model_only and args_cli.reset_action_noise_std is not None:
                reset_action_noise = getattr(runner.alg.policy, "reset_action_noise", None)
                if not callable(reset_action_noise):
                    raise RuntimeError("The loaded policy does not support action-noise reset.")
                reset_action_noise(args_cli.reset_action_noise_std)
                print(
                    "[INFO] Reset fixed action-noise std to "
                    f"{args_cli.reset_action_noise_std:g}; bounds="
                    f"({runner.alg.policy.action_noise_min_std:g}, "
                    f"{runner.alg.policy.action_noise_max_std:g})"
                )
            if hasattr(runner.alg, "set_learning_rate"):
                requested_lr = args_cli.learning_rate
                if requested_lr is None:
                    from simple7_finetune import checkpoint_learning_rate
                    requested_lr = checkpoint_learning_rate(
                        resume_path, runner.alg.min_learning_rate, runner.alg.max_learning_rate)
                    env_cfg.simple7_finetune_initial_learning_rate = requested_lr
                actual_lr = runner.alg.set_learning_rate(requested_lr)
                print(f"[INFO] Dual-camera PPO starts with fresh optimizer LR {actual_lr:g}")
            print(f"[G1 dual-camera transfer] {env_cfg.policy_initialization}")
        elif args_cli.transfer_without_loco_latent:
            from isaaclab_nav_task.navigation.config.g1.checkpoint_transfer import transfer_without_loco_latent
            env_cfg.policy_initialization = transfer_without_loco_latent(runner.alg.policy, resume_path)
            print(f"[G1 transfer] {env_cfg.policy_initialization}")
        else:
            runner.load(resume_path, load_optimizer=not args_cli.load_model_only)
            if args_cli.load_model_only and args_cli.reset_action_noise_std is not None:
                reset_action_noise = getattr(runner.alg.policy, "reset_action_noise", None)
                if not callable(reset_action_noise):
                    raise RuntimeError("The loaded policy does not support action-noise reset.")
                reset_action_noise(args_cli.reset_action_noise_std)
                print(
                    "[INFO] Reset fixed action-noise std to "
                    f"{args_cli.reset_action_noise_std:g}; bounds="
                    f"({runner.alg.policy.action_noise_min_std:g}, "
                    f"{runner.alg.policy.action_noise_max_std:g})"
                )
            if not args_cli.load_model_only:
                runner.current_learning_iteration += 1
            if hasattr(runner.alg, "set_learning_rate"):
                # Keep Adam moments, but enforce PPO's bounds after the saved
                # optimizer has restored its own learning rate. This also fixes
                # resume without an explicit LR when the saved rate is outside
                # the newly configured interval.
                restored_lr = runner.alg.optimizer.param_groups[0]["lr"]
                requested_lr = (agent_cfg.algorithm.learning_rate if args_cli.load_model_only
                                else args_cli.learning_rate if args_cli.learning_rate is not None else restored_lr)
                if args_cli.simple7_relaxed and args_cli.learning_rate is None:
                    from simple7_finetune import checkpoint_learning_rate
                    requested_lr = checkpoint_learning_rate(resume_path, runner.alg.min_learning_rate, runner.alg.max_learning_rate)
                    env_cfg.simple7_finetune_initial_learning_rate = requested_lr
                    print(f"[INFO] Relaxed fine-tune starts at saved SRU adaptive LR {requested_lr:g}; fresh optimizer and curriculum.")
                actual_lr = runner.alg.set_learning_rate(requested_lr)
                print(f"[INFO] PPO learning rate after load: {actual_lr:g} "
                      f"(min={runner.alg.min_learning_rate:g}, max={runner.alg.max_learning_rate:g})")
            elif args_cli.learning_rate is not None:
                # Other algorithms retain their existing restore behavior.
                runner.alg.learning_rate = args_cli.learning_rate
                for group in runner.alg.optimizer.param_groups:
                    group["lr"] = args_cli.learning_rate
            env_cfg.policy_initialization = {"mode": "model_only" if args_cli.load_model_only else "resume", "source_checkpoint": resume_path}
        if args_cli.load_model_only or args_cli.transfer_without_loco_latent:
            runner.current_learning_iteration = 0
    # Save configuration
    dump_yaml(os.path.join(log_dir, "params", "env.yaml"), env_cfg)
    dump_yaml(os.path.join(log_dir, "params", "agent.yaml"), agent_cfg)

    if args_cli.preflight_only:
        if args_cli.dual_camera:
            from isaaclab_nav_task.navigation.config.g1.dual_camera_validation import validate_dual_camera_run as validate_focus_run
        elif args_cli.terrain == "room_avoidance_simple7":
            from isaaclab_nav_task.navigation.config.g1.simple_navigation_validation import validate_simple_run as validate_focus_run
        else:
            from isaaclab_nav_task.navigation.config.g1.lowstep_focus_validation import validate_focus_run
        try:
            validate_focus_run(env, runner, resume_path, os.path.join(log_dir, "preflight.json"))
        finally:
            env.close()
        return

    # Run training
    runner.learn(num_learning_iterations=agent_cfg.max_iterations, init_at_random_ep_len=True)

    # Close the environment
    env.close()


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        import traceback, sys
        traceback.print_exc()
        sys.stderr.flush()
        raise
    finally:
        simulation_app.close()
