# Copyright (c) 2022-2025, Fan Yang and Per Frivik, ETH Zurich.
# All rights reserved.
#
# SPDX-License-Identifier: MIT

"""Deterministic privileged-teacher to deployable-SRU distillation.

The environment exposes the existing teacher ``policy`` observation exactly once.  The
student tensor is obtained by removing the privileged terms from that already-computed
tensor.  This is deliberately different from defining a second observation group with the
same delayed sensor terms: those terms mutate their delay buffers on every call.
"""

from __future__ import annotations

import hashlib
import math
import os
import statistics
import time
from collections import defaultdict, deque
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import torch
import torch.nn.functional as F
from tensordict import TensorDict
from torch.utils.tensorboard import SummaryWriter

import rsl_rl.modules as rsl_modules


TEACHER_POLICY_TERMS = (
    "base_lin_vel",
    "base_ang_vel",
    "projected_gravity",
    "last_action",
    "target_position",
    "waypoint_path",
    "low_level_depth_latent",
    "depth_image",
)

STUDENT_POLICY_TERMS = (
    "base_ang_vel",
    "projected_gravity",
    "last_action",
    "target_position",
    "low_level_depth_latent",
    "depth_image",
)


@dataclass(frozen=True)
class ObservationTermSlice:
    """Flattened slice occupied by one concatenated observation term."""

    name: str
    start: int
    stop: int

    @property
    def size(self) -> int:
        return self.stop - self.start


def build_term_slices(term_names: Sequence[str], term_dims: Sequence[Any]) -> dict[str, ObservationTermSlice]:
    """Build flattened term offsets from Isaac Lab ObservationManager metadata."""

    if len(term_names) != len(term_dims):
        raise ValueError(f"Observation term-name/dimension counts differ: {len(term_names)} != {len(term_dims)}")

    result: dict[str, ObservationTermSlice] = {}
    offset = 0
    for name, dims in zip(term_names, term_dims):
        if isinstance(dims, int):
            size = dims
        else:
            size = math.prod(tuple(dims))
        if size <= 0:
            raise ValueError(f"Observation term '{name}' has invalid flattened size {size} from {dims!r}.")
        result[name] = ObservationTermSlice(name=name, start=offset, stop=offset + size)
        offset += size
    return result


def select_observation_terms(
    observation: torch.Tensor,
    term_slices: Mapping[str, ObservationTermSlice],
    ordered_terms: Sequence[str],
) -> torch.Tensor:
    """Select and concatenate named terms while preserving the requested order."""

    missing = [name for name in ordered_terms if name not in term_slices]
    if missing:
        raise KeyError(f"Missing observation terms required for distillation: {missing}")
    return torch.cat(
        [observation[..., term_slices[name].start : term_slices[name].stop] for name in ordered_terms], dim=-1
    )


def dagger_student_probability(iteration: int, cfg: Any) -> float:
    """Return the scheduled probability that a newly reset episode is student-controlled."""

    start = float(cfg.student_action_prob_start)
    end = float(cfg.student_action_prob_end)
    warmup = int(cfg.student_action_warmup_iterations)
    ramp = int(cfg.student_action_ramp_iterations)
    if iteration < warmup:
        return start
    if ramp <= 0:
        return end
    alpha = min(max((iteration - warmup) / ramp, 0.0), 1.0)
    return start + alpha * (end - start)


def _config_to_dict(cfg: Any) -> dict[str, Any]:
    if hasattr(cfg, "to_dict"):
        return cfg.to_dict()
    if isinstance(cfg, Mapping):
        return dict(cfg)
    return dict(vars(cfg))


def _make_actor_critic(agent_cfg: Any, num_actor_obs: int, num_critic_obs: int, num_actions: int, device: str):
    cfg = _config_to_dict(agent_cfg)
    policy_cfg = dict(cfg["policy"])
    class_name = policy_cfg.pop("class_name")
    try:
        policy_cls = getattr(rsl_modules, class_name)
    except AttributeError as exc:
        raise ValueError(f"Unknown rsl_rl policy class '{class_name}'.") from exc

    obs_groups = cfg.get("obs_groups") or {"policy": ["policy"], "critic": ["critic"]}
    if tuple(obs_groups.get("policy", ())) != ("policy",) or tuple(obs_groups.get("critic", ())) != ("critic",):
        raise ValueError(
            "Distillation shape descriptors require direct policy and critic observation groups, "
            f"got {obs_groups!r}."
        )
    shape_observations = TensorDict(
        {
            "policy": torch.zeros(1, num_actor_obs, device=device),
            "critic": torch.zeros(1, num_critic_obs, device=device),
        },
        batch_size=[1],
        device=device,
    )
    policy = policy_cls(shape_observations, obs_groups, num_actions, **policy_cfg).to(device)
    if not hasattr(policy, "memory_a") or not hasattr(policy, "act_inference"):
        raise TypeError("Deterministic distillation currently requires a recurrent ActorCriticSRU-compatible policy.")
    return policy


def _checkpoint_sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _storage_dtype(name: str) -> torch.dtype:
    aliases = {
        "float16": torch.float16,
        "fp16": torch.float16,
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float32": torch.float32,
        "fp32": torch.float32,
    }
    try:
        return aliases[name.lower()]
    except KeyError as exc:
        raise ValueError(f"Unsupported distillation storage dtype '{name}'.") from exc


def _hidden_or_zeros(policy, batch_size: int) -> tuple[torch.Tensor, torch.Tensor]:
    hidden = policy.memory_a.hidden_states
    if hidden is None:
        hidden = policy.memory_a.rnn.init_state(batch_size, next(policy.parameters()).device)
    return tuple(value.detach().clone() for value in hidden)


def _clone_hidden(policy) -> tuple[torch.Tensor, torch.Tensor] | None:
    hidden = policy.memory_a.hidden_states
    if hidden is None:
        return None
    return tuple(value.detach().clone() for value in hidden)


def _set_hidden(policy, hidden: tuple[torch.Tensor, torch.Tensor] | None) -> None:
    policy.memory_a.hidden_states = hidden


def zero_done_actor_hidden(policy, dones: torch.Tensor) -> None:
    """Zero recurrent actor state for auto-reset environments without random cross-env copying."""

    hidden = policy.memory_a.hidden_states
    if hidden is None or not torch.any(dones):
        return
    keep = (~dones.bool()).to(dtype=hidden[0].dtype).view(1, -1, 1)
    policy.memory_a.hidden_states = tuple(value * keep for value in hidden)


class DeterministicDistillationRunner:
    """Online deterministic behavior cloning with an episode-level DAgger schedule."""

    def __init__(
        self,
        env,
        student_agent_cfg: Any,
        teacher_agent_cfg: Any,
        distill_cfg: Any,
        teacher_checkpoint: str,
        log_dir: str,
        student_init_checkpoint: str | None = None,
        resume_checkpoint: str | None = None,
    ):
        if student_init_checkpoint and resume_checkpoint:
            raise ValueError("Use either student_init_checkpoint or resume_checkpoint, not both.")
        if bool(student_agent_cfg.empirical_normalization) or bool(teacher_agent_cfg.empirical_normalization):
            raise NotImplementedError("This first distillation pipeline requires empirical_normalization=False.")

        self.env = env
        self.unwrapped_env = env.unwrapped
        self.student_agent_cfg = student_agent_cfg
        self.teacher_agent_cfg = teacher_agent_cfg
        self.cfg = distill_cfg
        self.device = str(student_agent_cfg.device)
        self.log_dir = os.path.abspath(log_dir)
        self.teacher_checkpoint = os.path.abspath(teacher_checkpoint)
        self.storage_dtype = _storage_dtype(distill_cfg.storage_dtype)
        self.current_iteration = -1

        reset_result = self.env.reset()
        if not isinstance(reset_result, tuple) or len(reset_result) != 2:
            raise RuntimeError("Expected the raw Gym environment reset() to return (observation_dict, extras).")
        self.observations, _ = reset_result
        if "policy" not in self.observations:
            raise KeyError(f"Distillation task must expose a policy group, got {list(self.observations.keys())}.")

        manager = self.unwrapped_env.observation_manager
        policy_term_names = tuple(manager.active_terms["policy"])
        # Both layouts are supported, but only the locomotion latent may be absent.
        has_loco_latent = "low_level_depth_latent" in policy_term_names
        self.teacher_policy_terms = tuple(
            name for name in TEACHER_POLICY_TERMS if has_loco_latent or name != "low_level_depth_latent"
        )
        self.student_policy_terms = tuple(
            name for name in STUDENT_POLICY_TERMS if has_loco_latent or name != "low_level_depth_latent"
        )
        if policy_term_names != self.teacher_policy_terms:
            raise RuntimeError(
                "The distillation task policy observation no longer matches the trained teacher term order. "
                f"Expected {self.teacher_policy_terms}, got {policy_term_names}."
            )
        self.policy_term_slices = build_term_slices(
            policy_term_names, manager.group_obs_term_dim["policy"]
        )

        teacher_obs = self.observations["policy"]
        student_obs = self._student_observation(teacher_obs)
        self.num_envs = int(self.unwrapped_env.num_envs)
        self.num_actions = int(self.unwrapped_env.action_manager.total_action_dim)
        self.student_obs_dim = int(student_obs.shape[-1])
        self.teacher_obs_dim = int(teacher_obs.shape[-1])
        self.critic_obs_dim = int(distill_cfg.critic_obs_dim)

        self.student = _make_actor_critic(
            student_agent_cfg, self.student_obs_dim, self.critic_obs_dim, self.num_actions, self.device
        )
        self.teacher = _make_actor_critic(
            teacher_agent_cfg, self.teacher_obs_dim, self.critic_obs_dim, self.num_actions, self.device
        )

        teacher_state = torch.load(self.teacher_checkpoint, map_location="cpu", weights_only=False)
        self.teacher.load_state_dict(teacher_state["model_state_dict"], strict=True)
        self.teacher_checkpoint_iteration = int(teacher_state.get("iter", -1))
        del teacher_state
        self.teacher.eval()
        self.teacher.requires_grad_(False)

        # The distilled artifact remains a standard full ActorCriticSRU checkpoint, but only
        # actor-side parameters learn during behavior cloning.
        for parameter in self.student.get_critic_parameters():
            parameter.requires_grad_(False)
        for noise_parameter_name in ("log_std", "std"):
            noise_parameter = getattr(self.student, noise_parameter_name, None)
            if noise_parameter is not None:
                noise_parameter.requires_grad_(False)
        self.trainable_parameters = [parameter for parameter in self.student.parameters() if parameter.requires_grad]
        self.optimizer = torch.optim.Adam(
            self.trainable_parameters,
            lr=float(distill_cfg.learning_rate),
            weight_decay=float(distill_cfg.weight_decay),
        )

        if student_init_checkpoint:
            init_state = torch.load(student_init_checkpoint, map_location="cpu", weights_only=False)
            self.student.load_state_dict(init_state["model_state_dict"], strict=True)
            del init_state
            print(f"[INFO] Initialized student weights from: {os.path.abspath(student_init_checkpoint)}")
        if resume_checkpoint:
            self.load(resume_checkpoint)

        _set_hidden(self.teacher, None)
        _set_hidden(self.student, None)
        self.student.eval()

        self.action_loss_weights = torch.tensor(
            tuple(distill_cfg.action_loss_weights), dtype=torch.float32, device=self.device
        )
        if self.action_loss_weights.numel() != self.num_actions:
            raise ValueError(
                f"action_loss_weights has {self.action_loss_weights.numel()} entries, expected {self.num_actions}."
            )
        if torch.any(self.action_loss_weights < 0) or self.action_loss_weights.sum() <= 0:
            raise ValueError("action_loss_weights must be non-negative and have a positive sum.")

        os.makedirs(self.log_dir, exist_ok=True)
        self.writer = SummaryWriter(log_dir=self.log_dir, flush_secs=10)
        self.teacher_checkpoint_sha256 = _checkpoint_sha256(self.teacher_checkpoint)
        self.student_behavior_mask = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._behavior_assignments_initialized = False
        self.reward_buffer: deque[float] = deque(maxlen=100)
        self.length_buffer: deque[float] = deque(maxlen=100)
        self.current_reward_sum = torch.zeros(self.num_envs, device=self.device)
        self.current_episode_length = torch.zeros(self.num_envs, device=self.device)

        if bool(distill_cfg.init_at_random_ep_len):
            self.unwrapped_env.episode_length_buf = torch.randint_like(
                self.unwrapped_env.episode_length_buf,
                high=int(self.unwrapped_env.max_episode_length),
            )

        print(
            "[INFO] Deterministic distillation dimensions: "
            f"student={self.student_obs_dim}, teacher={self.teacher_obs_dim}, "
            f"critic={self.critic_obs_dim}, actions={self.num_actions}"
        )
        print(f"[INFO] Teacher checkpoint: {self.teacher_checkpoint}")
        print(f"[INFO] Teacher checkpoint iteration: {self.teacher_checkpoint_iteration}")
        print(f"[INFO] Teacher checkpoint SHA256: {self.teacher_checkpoint_sha256}")

    def _student_observation(self, teacher_observation: torch.Tensor) -> torch.Tensor:
        return select_observation_terms(teacher_observation, self.policy_term_slices, self.student_policy_terms)

    def _sample_behavior_assignments(self, env_mask: torch.Tensor, probability: float) -> None:
        count = int(env_mask.sum().item())
        if count == 0:
            return
        samples = torch.rand(count, device=self.device) < probability
        self.student_behavior_mask[env_mask] = samples

    def _collect_rollout(self, iteration: int):
        steps = int(self.cfg.num_steps_per_env)
        probability = dagger_student_probability(iteration, self.cfg)
        if not self._behavior_assignments_initialized:
            self._sample_behavior_assignments(torch.ones_like(self.student_behavior_mask), probability)
            self._behavior_assignments_initialized = True

        teacher_obs = self.observations["policy"].to(self.device)
        student_obs = self._student_observation(teacher_obs)
        initial_hidden = _hidden_or_zeros(self.student, self.num_envs)

        observations = torch.empty(
            (steps, self.num_envs, self.student_obs_dim),
            dtype=self.storage_dtype,
            device=self.device,
        )
        targets = torch.empty((steps, self.num_envs, self.num_actions), device=self.device)
        dones_buffer = torch.empty((steps, self.num_envs), dtype=torch.bool, device=self.device)

        rollout_sq_error = torch.zeros(self.num_actions, device=self.device)
        rollout_abs_error = torch.zeros(self.num_actions, device=self.device)
        teacher_action_sum = torch.zeros(self.num_actions, device=self.device)
        student_action_sum = torch.zeros(self.num_actions, device=self.device)
        cosine_sum = torch.zeros((), device=self.device)
        executed_student_sum = torch.zeros((), device=self.device)
        episode_metrics: dict[str, list[float]] = defaultdict(list)

        self.student.eval()
        self.teacher.eval()
        start = time.time()
        for step in range(steps):
            observations[step].copy_(student_obs.to(dtype=self.storage_dtype))
            with torch.inference_mode():
                teacher_actions = self.teacher.act_inference(teacher_obs)
                student_actions = self.student.act_inference(student_obs)
            targets[step].copy_(teacher_actions)

            difference = student_actions - teacher_actions
            rollout_sq_error += difference.square().sum(dim=0)
            rollout_abs_error += difference.abs().sum(dim=0)
            teacher_action_sum += teacher_actions.sum(dim=0)
            student_action_sum += student_actions.sum(dim=0)
            cosine_sum += F.cosine_similarity(student_actions, teacher_actions, dim=-1, eps=1.0e-6).sum()
            executed_student_sum += self.student_behavior_mask.float().sum()

            behavior_actions = torch.where(
                self.student_behavior_mask.unsqueeze(-1), student_actions, teacher_actions
            )
            next_observations, rewards, terminated, truncated, extras = self.env.step(
                behavior_actions.to(self.unwrapped_env.device)
            )
            dones = (terminated | truncated).to(device=self.device, dtype=torch.bool)
            rewards = rewards.to(self.device)
            dones_buffer[step].copy_(dones)

            self.current_reward_sum += rewards
            self.current_episode_length += 1
            if torch.any(dones):
                self.reward_buffer.extend(self.current_reward_sum[dones].detach().cpu().tolist())
                self.length_buffer.extend(self.current_episode_length[dones].detach().cpu().tolist())
                self.current_reward_sum[dones] = 0
                self.current_episode_length[dones] = 0

            log = extras.get("log", extras.get("episode")) if isinstance(extras, Mapping) else None
            if log:
                for key, value in log.items():
                    if isinstance(value, torch.Tensor):
                        scalar = float(value.detach().float().mean().cpu())
                    else:
                        scalar = float(value)
                    episode_metrics[key].append(scalar)

            # env.step() has already reset done rows; clear recurrent state before the
            # returned first observation of the next episode is consumed.
            zero_done_actor_hidden(self.teacher, dones)
            zero_done_actor_hidden(self.student, dones)
            self._sample_behavior_assignments(dones, probability)

            self.observations = next_observations
            teacher_obs = next_observations["policy"].to(self.device)
            student_obs = self._student_observation(teacher_obs)

        collection_time = time.time() - start
        live_hidden = _clone_hidden(self.student)
        count = float(steps * self.num_envs)
        rollout_metrics = {
            "mse_per_dim": rollout_sq_error / count,
            "mae_per_dim": rollout_abs_error / count,
            "teacher_action_mean": teacher_action_sum / count,
            "student_action_mean": student_action_sum / count,
            "cosine": cosine_sum / count,
            "executed_student_fraction": executed_student_sum / count,
            "scheduled_student_probability": probability,
            "episode_metrics": episode_metrics,
        }
        return observations, targets, dones_buffer, initial_hidden, live_hidden, rollout_metrics, collection_time

    def _elementwise_loss(self, prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if self.cfg.loss_type == "mse":
            return (prediction - target).square()
        if self.cfg.loss_type == "smooth_l1":
            return F.smooth_l1_loss(prediction, target, reduction="none")
        raise ValueError(f"Unsupported deterministic distillation loss '{self.cfg.loss_type}'.")

    def _update_student(
        self,
        observations: torch.Tensor,
        targets: torch.Tensor,
        dones: torch.Tensor,
        initial_hidden: tuple[torch.Tensor, torch.Tensor],
        live_hidden: tuple[torch.Tensor, torch.Tensor] | None,
    ) -> dict[str, torch.Tensor | float]:
        self.student.train()
        num_epochs = int(self.cfg.num_learning_epochs)
        num_mini_batches = min(int(self.cfg.num_mini_batches), self.num_envs)
        total_loss = 0.0
        total_samples = 0
        squared_error = torch.zeros(self.num_actions, device=self.device)
        absolute_error = torch.zeros(self.num_actions, device=self.device)
        gradient_norm_sum = 0.0
        num_optimizer_steps = 0
        start = time.time()

        for _ in range(num_epochs):
            permutation = torch.randperm(self.num_envs, device=self.device)
            for env_ids in torch.tensor_split(permutation, num_mini_batches):
                if env_ids.numel() == 0:
                    continue
                h0 = initial_hidden[0][:, env_ids].detach().clone()
                c0 = initial_hidden[1][:, env_ids].detach().clone()
                _set_hidden(self.student, (h0, c0))
                self.student.linear_dropout_actor.reset_dropout_mask()

                loss = torch.zeros((), device=self.device)
                batch_sq = torch.zeros(self.num_actions, device=self.device)
                batch_abs = torch.zeros(self.num_actions, device=self.device)
                for step in range(observations.shape[0]):
                    obs = observations[step, env_ids].to(dtype=torch.float32)
                    target = targets[step, env_ids]
                    prediction = self.student.act_inference(obs)
                    elementwise = self._elementwise_loss(prediction, target)
                    loss = loss + (
                        elementwise * self.action_loss_weights
                    ).sum(dim=-1).mean() / self.action_loss_weights.sum()

                    difference = prediction.detach() - target
                    batch_sq += difference.square().sum(dim=0)
                    batch_abs += difference.abs().sum(dim=0)

                    # The next stored row is the first observation of a new episode for
                    # environments that terminated on this step.
                    zero_done_actor_hidden(self.student, dones[step, env_ids])

                loss = loss / observations.shape[0]
                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                gradient_norm = torch.nn.utils.clip_grad_norm_(
                    self.trainable_parameters, float(self.cfg.max_grad_norm)
                )
                self.optimizer.step()

                samples = int(observations.shape[0] * env_ids.numel())
                total_loss += float(loss.detach()) * samples
                total_samples += samples
                squared_error += batch_sq
                absolute_error += batch_abs
                gradient_norm_sum += float(gradient_norm)
                num_optimizer_steps += 1

        _set_hidden(self.student, live_hidden)
        self.student.linear_dropout_actor.reset_dropout_mask()
        self.student.eval()
        learning_time = time.time() - start
        denominator = max(total_samples, 1)
        return {
            "loss": total_loss / denominator,
            "mse_per_dim": squared_error / denominator,
            "mae_per_dim": absolute_error / denominator,
            "gradient_norm": gradient_norm_sum / max(num_optimizer_steps, 1),
            "learning_time": learning_time,
        }

    def _log(self, iteration: int, update, rollout, collection_time: float) -> None:
        action_names = ("vx", "vy", "yaw") if self.num_actions == 3 else tuple(
            f"action_{index}" for index in range(self.num_actions)
        )
        self.writer.add_scalar("Loss/behavior", update["loss"], iteration)
        self.writer.add_scalar("Loss/learning_rate", self.optimizer.param_groups[0]["lr"], iteration)
        self.writer.add_scalar("Optimization/gradient_norm", update["gradient_norm"], iteration)
        for index, name in enumerate(action_names):
            self.writer.add_scalar("Loss/action_mse/" + name, update["mse_per_dim"][index], iteration)
            self.writer.add_scalar("Loss/action_mae/" + name, update["mae_per_dim"][index], iteration)
            self.writer.add_scalar("Rollout/action_mse/" + name, rollout["mse_per_dim"][index], iteration)
            self.writer.add_scalar("Rollout/action_mae/" + name, rollout["mae_per_dim"][index], iteration)
            self.writer.add_scalar("Actions/teacher_mean/" + name, rollout["teacher_action_mean"][index], iteration)
            self.writer.add_scalar("Actions/student_mean/" + name, rollout["student_action_mean"][index], iteration)
        self.writer.add_scalar("Rollout/action_cosine", rollout["cosine"], iteration)
        self.writer.add_scalar(
            "DAgger/scheduled_student_probability", rollout["scheduled_student_probability"], iteration
        )
        self.writer.add_scalar("DAgger/executed_student_fraction", rollout["executed_student_fraction"], iteration)
        self.writer.add_scalar("Perf/collection_time", collection_time, iteration)
        self.writer.add_scalar("Perf/learning_time", update["learning_time"], iteration)
        fps = self.cfg.num_steps_per_env * self.num_envs / max(collection_time + update["learning_time"], 1.0e-6)
        self.writer.add_scalar("Perf/total_fps", fps, iteration)

        if self.reward_buffer:
            self.writer.add_scalar("Train/mean_reward", statistics.mean(self.reward_buffer), iteration)
            self.writer.add_scalar("Train/mean_episode_length", statistics.mean(self.length_buffer), iteration)
        for key, values in rollout["episode_metrics"].items():
            if values:
                self.writer.add_scalar(key if "/" in key else "Episode/" + key, statistics.mean(values), iteration)

        if iteration % int(self.cfg.log_interval) == 0:
            reward_text = f" reward={statistics.mean(self.reward_buffer):.3f}" if self.reward_buffer else ""
            print(
                f"[DISTILL {iteration:05d}] loss={update['loss']:.6f} "
                f"rollout_mse={float(rollout['mse_per_dim'].mean()):.6f} "
                f"student_control={float(rollout['executed_student_fraction']):.3f} "
                f"fps={fps:.0f}{reward_text}"
            )

    def learn(self, max_iterations: int | None = None) -> None:
        """Run online deterministic distillation up to ``max_iterations`` total updates."""

        total_iterations = int(self.cfg.max_iterations if max_iterations is None else max_iterations)
        start_iteration = self.current_iteration + 1
        for iteration in range(start_iteration, total_iterations):
            self.current_iteration = iteration
            rollout = self._collect_rollout(iteration)
            observations, targets, dones, initial_hidden, live_hidden, rollout_metrics, collection_time = rollout
            update = self._update_student(observations, targets, dones, initial_hidden, live_hidden)
            self._log(iteration, update, rollout_metrics, collection_time)

            if iteration % int(self.cfg.save_interval) == 0:
                self.save(os.path.join(self.log_dir, f"model_{iteration}.pt"))

        if self.current_iteration >= 0:
            self.save(os.path.join(self.log_dir, f"model_{self.current_iteration}.pt"))
        self.writer.flush()

    def save(self, path: str) -> None:
        infos = {
            "checkpoint_type": "deterministic_distillation",
            "teacher_checkpoint": self.teacher_checkpoint,
            "teacher_checkpoint_iteration": self.teacher_checkpoint_iteration,
            "teacher_checkpoint_sha256": self.teacher_checkpoint_sha256,
            "student_observation_terms": self.student_policy_terms,
            "teacher_observation_terms": self.teacher_policy_terms,
            "distillation_cfg": _config_to_dict(self.cfg),
        }
        torch.save(
            {
                "model_state_dict": self.student.state_dict(),
                "optimizer_state_dict": self.optimizer.state_dict(),
                "iter": self.current_iteration,
                "infos": infos,
            },
            path,
        )

    def load(self, path: str) -> None:
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        self.student.load_state_dict(checkpoint["model_state_dict"], strict=True)
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        self.current_iteration = int(checkpoint["iter"])
        print(f"[INFO] Resumed deterministic distillation from iteration {self.current_iteration}: {path}")

    def close(self) -> None:
        self.writer.close()
