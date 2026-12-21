# Copyright (c) 2021-2025, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import os
import statistics
import time
import torch
import warnings
from collections import deque
from copy import deepcopy
from tensordict import TensorDict

import rsl_rl
from rsl_rl.algorithms import MDPO, PPO, SPO
from rsl_rl.env import VecEnv
from rsl_rl.modules import (
    ActorCritic,
    ActorCriticRecurrent,
    ActorCriticSRU,
    resolve_rnd_config,
    resolve_symmetry_config,
)
from rsl_rl.utils import resolve_obs_groups, store_code_state


class OnPolicyRunner:
    """On-policy runner for training and evaluation of actor-critic methods."""

    def __init__(self, env: VecEnv, train_cfg: dict, log_dir: str | None = None, device: str = "cpu") -> None:
        # Construction pops class names and resolves nested configuration values. Keep
        # the caller-owned configuration intact so a config object can be reused.
        self.cfg = deepcopy(train_cfg)
        self.alg_cfg = deepcopy(self.cfg["algorithm"])
        self.policy_cfg = deepcopy(self.cfg["policy"])
        self.device = device
        self.env = env

        # Check if multi-GPU is enabled
        self._configure_multi_gpu()

        # Store training configuration
        self.num_steps_per_env = self.cfg["num_steps_per_env"]
        self.save_interval = self.cfg["save_interval"]

        # Query observations from environment for algorithm construction
        obs = self.env.get_observations()
        default_sets = ["critic"]
        if "rnd_cfg" in self.alg_cfg and self.alg_cfg["rnd_cfg"] is not None:
            default_sets.append("rnd_state")
        obs = self._resolve_and_filter_observations(obs, default_sets)

        # Create the algorithm
        self.alg = self._construct_algorithm(obs)

        # Decide whether to disable logging
        # Note: We only log from the process with rank 0 (main process)
        self.disable_logs = self.is_distributed and self.gpu_global_rank != 0

        # Logging
        self.log_dir = log_dir
        self.writer = None
        self.tot_timesteps = 0
        self.tot_time = 0
        self.current_learning_iteration = 0
        self.git_status_repos = [rsl_rl.__file__]

    def learn(self, num_learning_iterations: int, init_at_random_ep_len: bool = False) -> None:
        # Initialize writer
        self._prepare_logging_writer()

        # Randomize initial episode lengths (for exploration)
        if init_at_random_ep_len:
            self.env.episode_length_buf = torch.randint_like(
                self.env.episode_length_buf, high=int(self.env.max_episode_length)
            )

        # Start learning
        obs = self._filter_observations(self.env.get_observations()).to(self.device)
        self.train_mode()  # switch to train mode (for dropout for example)

        # Book keeping
        ep_infos = []
        rewbuffer = deque(maxlen=100)
        lenbuffer = deque(maxlen=100)
        cur_reward_sum = torch.zeros(self.env.num_envs, dtype=torch.float, device=self.device)
        cur_episode_length = torch.zeros(self.env.num_envs, dtype=torch.float, device=self.device)

        # Create buffers for logging extrinsic and intrinsic rewards
        if self.alg.rnd:
            erewbuffer = deque(maxlen=100)
            irewbuffer = deque(maxlen=100)
            cur_ereward_sum = torch.zeros(self.env.num_envs, dtype=torch.float, device=self.device)
            cur_ireward_sum = torch.zeros(self.env.num_envs, dtype=torch.float, device=self.device)

        # Older SRU experiments optionally shifted rewards for MDPO optimization.
        # Keep logging on the original environment reward.
        reward_shifting_value = self.cfg.get("reward_shifting_value", 0.0) if self.is_mdpo else 0.0

        # Ensure all parameters are in-synced
        if self.is_distributed:
            print(f"Synchronizing parameters for rank {self.gpu_global_rank}...")
            self.alg.broadcast_parameters()

        # Start training
        start_iter = self.current_learning_iteration
        tot_iter = start_iter + num_learning_iterations
        for it in range(start_iter, tot_iter):
            set_iteration = getattr(self.alg, "set_iteration", None)
            if callable(set_iteration):
                set_iteration(it, tot_iter)
            start = time.time()
            # Rollout
            with torch.inference_mode():
                for _ in range(self.num_steps_per_env):
                    # Sample actions
                    actions = self.alg.act(obs)
                    # Step the environment
                    obs, rewards, dones, extras = self.env.step(actions.to(self.env.device))
                    # Move to device and discard observation groups that are not consumed
                    # by any configured observation set.
                    obs = self._filter_observations(obs).to(self.device)
                    rewards, dones = rewards.to(self.device), dones.to(self.device)
                    training_rewards = rewards
                    if reward_shifting_value != 0.0:
                        training_rewards = rewards + reward_shifting_value
                    # Process the step
                    self.alg.process_env_step(obs, training_rewards, dones, extras)
                    # Extract intrinsic rewards (only for logging)
                    intrinsic_rewards = self.alg.intrinsic_rewards if self.alg.rnd else None
                    # Book keeping
                    if self.log_dir is not None:
                        if "episode" in extras:
                            ep_infos.append(extras["episode"])
                        elif "log" in extras:
                            ep_infos.append(extras["log"])
                        # Update rewards
                        if self.alg.rnd:
                            cur_ereward_sum += rewards
                            cur_ireward_sum += intrinsic_rewards
                            cur_reward_sum += rewards + intrinsic_rewards
                        else:
                            cur_reward_sum += rewards
                        # Update episode length
                        cur_episode_length += 1
                        # Clear data for completed episodes
                        new_ids = (dones > 0).nonzero(as_tuple=False)
                        rewbuffer.extend(cur_reward_sum[new_ids][:, 0].cpu().numpy().tolist())
                        lenbuffer.extend(cur_episode_length[new_ids][:, 0].cpu().numpy().tolist())
                        cur_reward_sum[new_ids] = 0
                        cur_episode_length[new_ids] = 0
                        if self.alg.rnd:
                            erewbuffer.extend(cur_ereward_sum[new_ids][:, 0].cpu().numpy().tolist())
                            irewbuffer.extend(cur_ireward_sum[new_ids][:, 0].cpu().numpy().tolist())
                            cur_ereward_sum[new_ids] = 0
                            cur_ireward_sum[new_ids] = 0

                stop = time.time()
                collection_time = stop - start
                start = stop

                # Compute returns
                self.alg.compute_returns(obs)

            # Clone rollout dropout masks outside inference mode so autograd can
            # safely reuse them during the recurrent policy update.
            update_dropout_masks = getattr(self.alg, "update_dropout_masks", None)
            if callable(update_dropout_masks):
                update_dropout_masks()

            # Update policy
            loss_dict = self.alg.update()

            reset_dropout_masks = getattr(self.alg, "reset_dropout_masks", None)
            if callable(reset_dropout_masks):
                reset_dropout_masks()

            stop = time.time()
            learn_time = stop - start
            self.current_learning_iteration = it

            if self.log_dir is not None and not self.disable_logs:
                # Log information
                self.log(locals())
                # Save model
                if it % self.save_interval == 0:
                    self.save(os.path.join(self.log_dir, f"model_{it}.pt"))

            # Clear episode infos
            ep_infos.clear()
            # Save code state
            if it == start_iter and self.log_dir is not None and not self.disable_logs:
                # Obtain all the diff files
                git_file_paths = store_code_state(self.log_dir, self.git_status_repos)
                # If possible store them to wandb or neptune
                if self.logger_type in ["wandb", "neptune"] and git_file_paths:
                    for path in git_file_paths:
                        self.writer.save_file(path)

        # Save the final model after training
        if self.log_dir is not None and not self.disable_logs:
            self.save(os.path.join(self.log_dir, f"model_{self.current_learning_iteration}.pt"))

    def log(self, locs: dict, width: int = 80, pad: int = 35) -> None:
        # Compute the collection size
        collection_size = self.num_steps_per_env * self.env.num_envs * self.gpu_world_size
        # Update total time-steps and time
        self.tot_timesteps += collection_size
        self.tot_time += locs["collection_time"] + locs["learn_time"]
        iteration_time = locs["collection_time"] + locs["learn_time"]

        # Log episode information
        ep_string = ""
        if locs["ep_infos"]:
            for key in locs["ep_infos"][0]:
                infotensor = torch.tensor([], device=self.device)
                for ep_info in locs["ep_infos"]:
                    # Handle scalar and zero dimensional tensor infos
                    if key not in ep_info:
                        continue
                    if not isinstance(ep_info[key], torch.Tensor):
                        ep_info[key] = torch.Tensor([ep_info[key]])
                    if len(ep_info[key].shape) == 0:
                        ep_info[key] = ep_info[key].unsqueeze(0)
                    infotensor = torch.cat((infotensor, ep_info[key].to(self.device)))
                value = torch.mean(infotensor)
                # Log to logger and terminal
                if "/" in key:
                    self.writer.add_scalar(key, value, locs["it"])
                    ep_string += f"""{f"{key}:":>{pad}} {value:.4f}\n"""
                else:
                    self.writer.add_scalar("Episode/" + key, value, locs["it"])
                    ep_string += f"""{f"Mean episode {key}:":>{pad}} {value:.4f}\n"""

        mean_std = self.alg.policy.action_std.mean()
        fps = int(collection_size / (locs["collection_time"] + locs["learn_time"]))

        # Log losses
        for key, value in locs["loss_dict"].items():
            self.writer.add_scalar(f"Loss/{key}", value, locs["it"])
        self.writer.add_scalar("Loss/learning_rate", self.alg.learning_rate, locs["it"])

        # Log noise std
        self.writer.add_scalar("Policy/mean_noise_std", mean_std.item(), locs["it"])

        # Log performance
        self.writer.add_scalar("Perf/total_fps", fps, locs["it"])
        self.writer.add_scalar("Perf/collection time", locs["collection_time"], locs["it"])
        self.writer.add_scalar("Perf/learning_time", locs["learn_time"], locs["it"])

        # Log training
        if len(locs["rewbuffer"]) > 0:
            # Separate logging for intrinsic and extrinsic rewards
            if hasattr(self.alg, "rnd") and self.alg.rnd:
                self.writer.add_scalar("Rnd/mean_extrinsic_reward", statistics.mean(locs["erewbuffer"]), locs["it"])
                self.writer.add_scalar("Rnd/mean_intrinsic_reward", statistics.mean(locs["irewbuffer"]), locs["it"])
                self.writer.add_scalar("Rnd/weight", self.alg.rnd.weight, locs["it"])
            # Everything else
            self.writer.add_scalar("Train/mean_reward", statistics.mean(locs["rewbuffer"]), locs["it"])
            self.writer.add_scalar("Train/mean_episode_length", statistics.mean(locs["lenbuffer"]), locs["it"])
            if self.logger_type != "wandb":  # wandb does not support non-integer x-axis logging
                self.writer.add_scalar("Train/mean_reward/time", statistics.mean(locs["rewbuffer"]), self.tot_time)
                self.writer.add_scalar(
                    "Train/mean_episode_length/time", statistics.mean(locs["lenbuffer"]), self.tot_time
                )

        str = f" \033[1m Learning iteration {locs['it']}/{locs['tot_iter']} \033[0m "

        if len(locs["rewbuffer"]) > 0:
            log_string = (
                f"""{"#" * width}\n"""
                f"""{str.center(width, " ")}\n\n"""
                f"""{"Computation:":>{pad}} {fps:.0f} steps/s (collection: {locs["collection_time"]:.3f}s, learning {
                    locs["learn_time"]:.3f}s)\n"""
                f"""{"Mean action noise std:":>{pad}} {mean_std.item():.2f}\n"""
            )
            # Print losses
            for key, value in locs["loss_dict"].items():
                log_string += f"""{f"Mean {key} loss:":>{pad}} {value:.4f}\n"""
            # Print rewards
            if hasattr(self.alg, "rnd") and self.alg.rnd:
                log_string += (
                    f"""{"Mean extrinsic reward:":>{pad}} {statistics.mean(locs["erewbuffer"]):.2f}\n"""
                    f"""{"Mean intrinsic reward:":>{pad}} {statistics.mean(locs["irewbuffer"]):.2f}\n"""
                )
            log_string += f"""{"Mean reward:":>{pad}} {statistics.mean(locs["rewbuffer"]):.2f}\n"""
            # Print episode information
            log_string += f"""{"Mean episode length:":>{pad}} {statistics.mean(locs["lenbuffer"]):.2f}\n"""
        else:
            log_string = (
                f"""{"#" * width}\n"""
                f"""{str.center(width, " ")}\n\n"""
                f"""{"Computation:":>{pad}} {fps:.0f} steps/s (collection: {locs["collection_time"]:.3f}s, learning {
                    locs["learn_time"]:.3f}s)\n"""
                f"""{"Mean action noise std:":>{pad}} {mean_std.item():.2f}\n"""
            )
            for key, value in locs["loss_dict"].items():
                log_string += f"""{f"{key}:":>{pad}} {value:.4f}\n"""

        log_string += ep_string
        log_string += (
            f"""{"-" * width}\n"""
            f"""{"Total timesteps:":>{pad}} {self.tot_timesteps}\n"""
            f"""{"Iteration time:":>{pad}} {iteration_time:.2f}s\n"""
            f"""{"Time elapsed:":>{pad}} {time.strftime("%H:%M:%S", time.gmtime(self.tot_time))}\n"""
            f"""{"ETA:":>{pad}} {
                time.strftime(
                    "%H:%M:%S",
                    time.gmtime(
                        self.tot_time
                        / (locs["it"] - locs["start_iter"] + 1)
                        * (locs["start_iter"] + locs["num_learning_iterations"] - locs["it"])
                    ),
                )
            }\n"""
        )
        print(log_string)

    def _avoidance_training_env(self):
        """Keep room curriculum checkpointing isolated from other tasks/playback."""
        env = getattr(self.env, "unwrapped", self.env)
        cfg = getattr(env, "cfg", None)
        if (getattr(cfg, "room_avoidance_only", False)
                and not getattr(cfg, "room_avoidance_evaluation", False)):
            return env
        return None

    def save(self, path: str, infos: dict | None = None) -> None:
        # Save model
        saved_dict = {
            "model_state_dict": self.alg.policy.state_dict(),
            "optimizer_state_dict": self.alg.optimizer.state_dict(),
            "iter": self.current_learning_iteration,
            "infos": infos,
        }
        get_extra_checkpoint_state = getattr(self.alg, "get_extra_checkpoint_state", None)
        if callable(get_extra_checkpoint_state):
            saved_dict.update(get_extra_checkpoint_state())
        # Save RND model if used
        if hasattr(self.alg, "rnd") and self.alg.rnd:
            saved_dict["rnd_state_dict"] = self.alg.rnd.state_dict()
            saved_dict["rnd_optimizer_state_dict"] = self.alg.rnd_optimizer.state_dict()
        avoidance_env = self._avoidance_training_env()
        if avoidance_env is not None:
            from isaaclab_nav_task.navigation.mdp.navigation.room_avoidance import export_avoidance_state
            saved_dict["room_avoidance_state"] = export_avoidance_state(avoidance_env)
        torch.save(saved_dict, path)

        # Upload model to external logging service
        if getattr(self, "logger_type", None) in ["neptune", "wandb"] and not self.disable_logs:
            self.writer.save_model(path, self.current_learning_iteration)

    def load(self, path: str, load_optimizer: bool = True, map_location: str | None = None) -> dict:
        loaded_dict = torch.load(path, weights_only=False, map_location=map_location)
        avoidance_env = self._avoidance_training_env()
        if load_optimizer and avoidance_env is not None and "room_avoidance_state" not in loaded_dict:
            raise ValueError(
                "Avoidance continuation requires a checkpoint with room_avoidance_state. "
                "Use avoid-scratch-train to initialize a new navigation policy."
            )
        # Load model. Legacy SRU checkpoints kept normalizers outside of the
        # policy, so their model state legitimately lacks normalizer buffers.
        has_external_normalizers = any(
            key in loaded_dict for key in ("obs_norm_state_dict", "critic_obs_norm_state_dict")
        )
        resumed_training = self.alg.policy.load_state_dict(
            loaded_dict["model_state_dict"], strict=not has_external_normalizers
        )
        load_extra_checkpoint_state = getattr(self.alg, "load_extra_checkpoint_state", None)
        if callable(load_extra_checkpoint_state):
            load_extra_checkpoint_state(loaded_dict, load_optimizer=load_optimizer)
        if has_external_normalizers:
            self._load_external_normalizers(loaded_dict)
        # Load RND model if used
        if hasattr(self.alg, "rnd") and self.alg.rnd and "rnd_state_dict" in loaded_dict:
            self.alg.rnd.load_state_dict(loaded_dict["rnd_state_dict"])
        # Load optimizer if used
        if load_optimizer and resumed_training and "optimizer_state_dict" in loaded_dict:
            # Algorithm optimizer
            self.alg.optimizer.load_state_dict(loaded_dict["optimizer_state_dict"])
            # RND optimizer if used
            if hasattr(self.alg, "rnd") and self.alg.rnd:
                self.alg.rnd_optimizer.load_state_dict(loaded_dict["rnd_optimizer_state_dict"])
        # Load current learning iteration
        if resumed_training:
            self.current_learning_iteration = loaded_dict["iter"]
        if load_optimizer and resumed_training and avoidance_env is not None:
            from isaaclab_nav_task.navigation.mdp.navigation.room_avoidance import restore_avoidance_state
            # A checkpoint retains curriculum/sampler state, not a live PhysX
            # world. Start new episodes under the restored stage and clear the
            # pre-load active routes instead of pretending to replay them.
            # Isaac may cache physics tensors during an inference rollout;
            # resetting them must use the same context as the native rollout.
            with torch.inference_mode():
                restore_avoidance_state(avoidance_env, loaded_dict["room_avoidance_state"])
                self.env.reset()
            print("[INFO] Restored avoidance curriculum/sampler; started fresh physical episodes.")
        return loaded_dict.get("infos")

    def get_inference_policy(self, device: str | None = None) -> callable:
        self.eval_mode()  # Switch to evaluation mode (e.g. for dropout)
        if device is not None:
            self.alg.policy.to(device)
        return self.alg.policy.act_inference

    def get_policy_reset(self, device: str | None = None) -> callable:
        """Return the reset function used to clear recurrent inference state."""
        self.eval_mode()
        if device is not None:
            self.alg.policy.to(device)
        return self.alg.policy.reset

    def train_mode(self) -> None:
        # PPO
        self.alg.policy.train()
        if hasattr(self.alg, "policy_2"):
            self.alg.policy_2.train()
        # RND
        if hasattr(self.alg, "rnd") and self.alg.rnd:
            self.alg.rnd.train()

    def eval_mode(self) -> None:
        # PPO
        self.alg.policy.eval()
        if hasattr(self.alg, "policy_2"):
            self.alg.policy_2.eval()
        # RND
        if hasattr(self.alg, "rnd") and self.alg.rnd:
            self.alg.rnd.eval()

    def add_git_repo_to_log(self, repo_file_path: str) -> None:
        self.git_status_repos.append(repo_file_path)

    def _configure_multi_gpu(self) -> None:
        """Configure multi-gpu training."""
        # Check if distributed training is enabled
        self.gpu_world_size = int(os.getenv("WORLD_SIZE", "1"))
        self.is_distributed = self.gpu_world_size > 1

        # If not distributed training, set local and global rank to 0 and return
        if not self.is_distributed:
            self.gpu_local_rank = 0
            self.gpu_global_rank = 0
            self.multi_gpu_cfg = None
            return

        # Get rank and world size
        self.gpu_local_rank = int(os.getenv("LOCAL_RANK", "0"))
        self.gpu_global_rank = int(os.getenv("RANK", "0"))

        # Make a configuration dictionary
        self.multi_gpu_cfg = {
            "global_rank": self.gpu_global_rank,  # Rank of the main process
            "local_rank": self.gpu_local_rank,  # Rank of the current process
            "world_size": self.gpu_world_size,  # Total number of processes
        }

        # Check if user has device specified for local rank
        if self.device != f"cuda:{self.gpu_local_rank}":
            raise ValueError(
                f"Device '{self.device}' does not match expected device for local rank '{self.gpu_local_rank}'."
            )
        # Validate multi-gpu configuration
        if self.gpu_local_rank >= self.gpu_world_size:
            raise ValueError(
                f"Local rank '{self.gpu_local_rank}' is greater than or equal to world size '{self.gpu_world_size}'."
            )
        if self.gpu_global_rank >= self.gpu_world_size:
            raise ValueError(
                f"Global rank '{self.gpu_global_rank}' is greater than or equal to world size '{self.gpu_world_size}'."
            )

        # Initialize torch distributed
        torch.distributed.init_process_group(backend="nccl", rank=self.gpu_global_rank, world_size=self.gpu_world_size)
        # Set device to the local rank
        torch.cuda.set_device(self.gpu_local_rank)

    def _resolve_and_filter_observations(self, obs: TensorDict, default_sets: list[str]) -> TensorDict:
        """Resolve observation sets and retain only the groups consumed by them."""
        configured_groups = deepcopy(self.cfg.get("obs_groups", {}))
        self.cfg["obs_groups"] = resolve_obs_groups(obs, configured_groups, default_sets)
        self._obs_group_names = tuple(
            dict.fromkeys(group for groups in self.cfg["obs_groups"].values() for group in groups)
        )
        return self._filter_observations(obs)

    def _filter_observations(self, obs: TensorDict) -> TensorDict:
        """Select top-level groups used by policy, critic, RND, or teacher."""
        missing_groups = [group for group in self._obs_group_names if group not in obs]
        if missing_groups:
            raise KeyError(f"Environment observations are missing configured groups: {missing_groups}")
        return obs.select(*self._obs_group_names)

    def _load_external_normalizers(self, checkpoint: dict) -> None:
        """Migrate normalizer state saved by the pre-3.1 SRU runner."""
        normalizer_states = (
            ("actor_obs_normalizer", checkpoint.get("obs_norm_state_dict")),
            ("critic_obs_normalizer", checkpoint.get("critic_obs_norm_state_dict")),
        )
        policies = [self.alg.policy]
        if hasattr(self.alg, "policy_2"):
            policies.append(self.alg.policy_2)

        for attribute_name, state_dict in normalizer_states:
            if state_dict is None:
                continue
            for policy in policies:
                normalizer = getattr(policy, attribute_name, None)
                if normalizer is None or isinstance(normalizer, torch.nn.Identity):
                    warnings.warn(
                        f"Checkpoint contains external {attribute_name} state, but policy normalization is disabled.",
                        stacklevel=2,
                    )
                    continue
                # The legacy normalizer kept count as a Python integer, so its state
                # dictionary has no count buffer.
                normalizer.load_state_dict(state_dict, strict=False)

    def _construct_algorithm(self, obs: TensorDict) -> PPO | SPO | MDPO:
        """Construct the actor-critic algorithm."""
        alg_cfg = deepcopy(self.alg_cfg)
        policy_cfg = deepcopy(self.policy_cfg)

        # Resolve RND and symmetry on construction-local copies.
        alg_cfg = resolve_rnd_config(alg_cfg, obs, self.cfg["obs_groups"], self.env)
        alg_cfg = resolve_symmetry_config(alg_cfg, self.env)

        # Resolve deprecated normalization config.
        if self.cfg.get("empirical_normalization") is not None:
            warnings.warn(
                "The empirical_normalization parameter is deprecated. Please set actor_obs_normalization and "
                "critic_obs_normalization as part of the policy configuration instead.",
                DeprecationWarning,
            )
            if policy_cfg.get("actor_obs_normalization") is None:
                policy_cfg["actor_obs_normalization"] = self.cfg["empirical_normalization"]
            if policy_cfg.get("critic_obs_normalization") is None:
                policy_cfg["critic_obs_normalization"] = self.cfg["empirical_normalization"]

        actor_critic_class = eval(policy_cfg.pop("class_name"))
        actor_critic: ActorCritic | ActorCriticRecurrent | ActorCriticSRU = actor_critic_class(
            obs, self.cfg["obs_groups"], self.env.num_actions, **deepcopy(policy_cfg)
        ).to(self.device)

        alg_class = eval(alg_cfg.pop("class_name"))
        self.is_mdpo = issubclass(alg_class, MDPO)
        if self.is_mdpo:
            actor_critic_2: ActorCritic | ActorCriticRecurrent | ActorCriticSRU = actor_critic_class(
                obs, self.cfg["obs_groups"], self.env.num_actions, **deepcopy(policy_cfg)
            ).to(self.device)
            alg = alg_class(
                actor_critic,
                policy_2=actor_critic_2,
                device=self.device,
                **alg_cfg,
                multi_gpu_cfg=self.multi_gpu_cfg,
            )
        else:
            alg = alg_class(actor_critic, device=self.device, **alg_cfg, multi_gpu_cfg=self.multi_gpu_cfg)

        alg.init_storage(
            "rl",
            self.env.num_envs,
            self.num_steps_per_env,
            obs,
            [self.env.num_actions],
        )
        return alg

    def _prepare_logging_writer(self) -> None:
        """Prepare the logging writers."""
        if self.log_dir is not None and self.writer is None and not self.disable_logs:
            # Launch either Tensorboard or Neptune or Tensorboard summary writer, default: Tensorboard.
            self.logger_type = self.cfg.get("logger", "tensorboard")
            self.logger_type = self.logger_type.lower()

            if self.logger_type == "neptune":
                from rsl_rl.utils.neptune_utils import NeptuneSummaryWriter

                self.writer = NeptuneSummaryWriter(log_dir=self.log_dir, flush_secs=10, cfg=self.cfg)
                self.writer.log_config(self.env.cfg, self.cfg, self.alg_cfg, self.policy_cfg)
            elif self.logger_type == "wandb":
                from rsl_rl.utils.wandb_utils import WandbSummaryWriter

                self.writer = WandbSummaryWriter(log_dir=self.log_dir, flush_secs=10, cfg=self.cfg)
                self.writer.log_config(self.env.cfg, self.cfg, self.alg_cfg, self.policy_cfg)
            elif self.logger_type == "tensorboard":
                from torch.utils.tensorboard import SummaryWriter

                self.writer = SummaryWriter(log_dir=self.log_dir, flush_secs=10)
            else:
                raise ValueError("Logger type not found. Please choose 'neptune', 'wandb' or 'tensorboard'.")
