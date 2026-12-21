# Copyright (c) 2021-2026, ETH Zurich and NVIDIA CORPORATION
# Modified by Fan Yang, ETH Zurich 2025-2026
# SPDX-License-Identifier: BSD-3-Clause

"""Mutual-distillation policy optimization for the RSL-RL 3.1 TensorDict API."""

from __future__ import annotations

import math
import warnings
from itertools import chain

import torch
import torch.nn as nn
from tensordict import TensorDict

from rsl_rl.storage import RolloutStorage

try:
    from rsl_rl.algorithms.optim import SingleDeviceMuonWithAuxAdam

    MUON_AVAILABLE = True
except ImportError:
    MUON_AVAILABLE = False


EPSILON = 1e-7


def _kl_gaussian(mu_t: torch.Tensor, std_t: torch.Tensor, mu_s: torch.Tensor, std_s: torch.Tensor) -> torch.Tensor:
    """Compute ``KL(teacher || student)`` for diagonal Gaussian policies."""
    std_t = std_t.clamp_min(EPSILON)
    std_s = std_s.clamp_min(EPSILON)
    var_t = std_t.square()
    var_s = std_s.square()
    return (torch.log(std_s) - torch.log(std_t) + (var_t + (mu_t - mu_s).square()) / (2.0 * var_s) - 0.5).sum(dim=-1)


def _zero_hidden_state(hidden_state):
    """Create a zero hidden state with the same nested structure as ``hidden_state``."""
    if hidden_state is None:
        return None
    if isinstance(hidden_state, (tuple, list)):
        return type(hidden_state)(_zero_hidden_state(value) for value in hidden_state)
    return torch.zeros_like(hidden_state)


class MDPO:
    """PPO with two independently initialized policies and mutual KL distillation.

    Environments are split evenly between the policies. The primary policy is exposed
    through :attr:`policy`, matching the RSL-RL runner contract and deployment path.
    """

    def __init__(
        self,
        policy: nn.Module,
        policy_2: nn.Module | None = None,
        num_learning_epochs: int = 1,
        num_mini_batches: int = 1,
        clip_param: float = 0.2,
        value_clip_param: float = 0.5,
        gamma: float = 0.998,
        lam: float = 0.95,
        value_loss_coef: float = 1.0,
        distill_coef: float = 0.02,
        entropy_coef: float = 0.0,
        learning_rate: float = 1e-3,
        min_learning_rate: float = 1e-7,
        weight_decay: float = 0.0,
        max_grad_norm: float = 1.0,
        use_clipped_value_loss: bool = True,
        schedule: str = "linear",
        desired_kl: float | None = 0.01,
        normalize_advantage_per_mini_batch: bool = False,
        device: str = "cpu",
        use_muon: bool = True,
        rnd_cfg: dict | None = None,
        symmetry_cfg: dict | None = None,
        multi_gpu_cfg: dict | None = None,
        **_kwargs,
    ) -> None:
        if policy_2 is None:
            raise ValueError("MDPO requires a separately initialized second policy.")
        if rnd_cfg is not None or symmetry_cfg is not None:
            raise NotImplementedError("MDPO currently does not support RND or symmetry augmentation.")

        self.device = device
        self.policy = policy.to(device)
        self.policy_2 = policy_2.to(device)
        # Backward-compatible names used by older playback/checkpoint code.
        self.actor_critic_1 = self.policy
        self.actor_critic_2 = self.policy_2
        self.rnd = None

        self.is_multi_gpu = multi_gpu_cfg is not None
        if multi_gpu_cfg is None:
            self.gpu_global_rank = 0
            self.gpu_world_size = 1
        else:
            self.gpu_global_rank = multi_gpu_cfg["global_rank"]
            self.gpu_world_size = multi_gpu_cfg["world_size"]

        self.schedule = schedule
        self.learning_rate = learning_rate
        self.max_learning_rate = learning_rate
        self.min_learning_rate = min_learning_rate
        self.weight_decay = weight_decay
        self.desired_kl = desired_kl
        self.normalize_advantage_per_mini_batch = normalize_advantage_per_mini_batch

        self.optimizer_1 = self._create_optimizer(self.policy, learning_rate, use_muon)
        self.optimizer_2 = self._create_optimizer(self.policy_2, learning_rate, use_muon)
        # Primary aliases required by the generic runner.
        self.optimizer = self.optimizer_1

        self.storage_1: RolloutStorage | None = None
        self.storage_2: RolloutStorage | None = None
        self.indices_1: torch.Tensor | None = None
        self.indices_2: torch.Tensor | None = None
        self.transition_1 = RolloutStorage.Transition()
        self.transition_2 = RolloutStorage.Transition()

        self.clip_param = clip_param
        self.value_clip_param = value_clip_param
        self.num_learning_epochs = num_learning_epochs
        self.num_mini_batches = num_mini_batches
        self.distill_coef = distill_coef
        self.value_loss_coef = value_loss_coef
        self.entropy_coef = entropy_coef
        self.gamma = gamma
        self.lam = lam
        self.max_grad_norm = max_grad_norm
        self.use_clipped_value_loss = use_clipped_value_loss
        self._iteration = 0
        self._max_iterations = 1

    def _create_optimizer(self, policy: nn.Module, learning_rate: float, use_muon: bool):
        if use_muon and MUON_AVAILABLE:
            hidden_weights, auxiliary_params = self._separate_parameters(policy)
            optimizer = SingleDeviceMuonWithAuxAdam(
                [
                    {
                        "params": hidden_weights,
                        "use_muon": True,
                        "lr": learning_rate,
                        "weight_decay": self.weight_decay,
                    },
                    {
                        "params": auxiliary_params,
                        "use_muon": False,
                        "lr": learning_rate,
                        "betas": (0.9, 0.999),
                        "weight_decay": self.weight_decay,
                    },
                ]
            )
            print("[MDPO] Using Muon for matrix weights and AdamW for auxiliary parameters")
            return optimizer
        if use_muon and not MUON_AVAILABLE:
            warnings.warn("Muon is unavailable; MDPO is falling back to Adam.", stacklevel=2)
        return torch.optim.Adam(policy.parameters(), lr=learning_rate, weight_decay=self.weight_decay)

    def _separate_parameters(self, policy: nn.Module) -> tuple[list[nn.Parameter], list[nn.Parameter]]:
        last_actor_layer = self._find_last_linear_layer(policy, "actor")
        last_critic_layer = self._find_last_linear_layer(policy, "critic")
        hidden_weights: list[nn.Parameter] = []
        auxiliary_params: list[nn.Parameter] = []
        for parameter in policy.parameters():
            is_output_weight = (last_actor_layer is not None and parameter is last_actor_layer.weight) or (
                last_critic_layer is not None and parameter is last_critic_layer.weight
            )
            if parameter.ndim >= 2 and not is_output_weight:
                hidden_weights.append(parameter)
            else:
                auxiliary_params.append(parameter)
        return hidden_weights, auxiliary_params

    @staticmethod
    def _find_last_linear_layer(policy: nn.Module, attribute_name: str) -> nn.Linear | None:
        module = getattr(policy, attribute_name, None)
        if module is None:
            return None
        linear_layers = [child for child in module.modules() if isinstance(child, nn.Linear)]
        return linear_layers[-1] if linear_layers else None

    def init_storage(
        self,
        training_type: str,
        num_envs: int,
        num_transitions_per_env: int,
        obs: TensorDict,
        actions_shape: tuple[int] | list[int],
    ) -> None:
        if training_type != "rl":
            raise ValueError("MDPO only supports reinforcement-learning storage.")
        if num_envs < 2 or num_envs % 2 != 0:
            raise ValueError("MDPO requires an even number of environments greater than or equal to two.")

        self.indices_1 = torch.arange(1, num_envs, 2, device=self.device)
        self.indices_2 = torch.arange(0, num_envs, 2, device=self.device)
        self.storage_1 = RolloutStorage(
            "rl",
            len(self.indices_1),
            num_transitions_per_env,
            obs[self.indices_1],
            actions_shape,
            self.device,
        )
        self.storage_2 = RolloutStorage(
            "rl",
            len(self.indices_2),
            num_transitions_per_env,
            obs[self.indices_2],
            actions_shape,
            self.device,
        )

    def set_iteration(self, iteration: int, max_iterations: int) -> None:
        self._iteration = iteration
        self._max_iterations = max(1, max_iterations)

    def act(self, obs: TensorDict) -> torch.Tensor:
        obs_1 = obs[self.indices_1]
        obs_2 = obs[self.indices_2]

        if self.policy.is_recurrent:
            self.transition_1.hidden_states = self.policy.get_hidden_states()
        if self.policy_2.is_recurrent:
            self.transition_2.hidden_states = self.policy_2.get_hidden_states()

        self.transition_1.actions = self.policy.act(obs_1).detach()
        self.transition_2.actions = self.policy_2.act(obs_2).detach()
        self.transition_1.values = self.policy.evaluate(obs_1).detach()
        self.transition_2.values = self.policy_2.evaluate(obs_2).detach()
        self.transition_1.actions_log_prob = self.policy.get_actions_log_prob(self.transition_1.actions).detach()
        self.transition_2.actions_log_prob = self.policy_2.get_actions_log_prob(self.transition_2.actions).detach()
        self.transition_1.action_mean = self.policy.action_mean.detach()
        self.transition_1.action_sigma = self.policy.action_std.detach()
        self.transition_2.action_mean = self.policy_2.action_mean.detach()
        self.transition_2.action_sigma = self.policy_2.action_std.detach()
        self.transition_1.observations = obs_1
        self.transition_2.observations = obs_2

        actions = torch.empty(obs.batch_size[0], *self.transition_1.actions.shape[1:], device=self.device)
        actions[self.indices_1] = self.transition_1.actions
        actions[self.indices_2] = self.transition_2.actions
        return actions

    def process_env_step(
        self,
        obs: TensorDict,
        rewards: torch.Tensor,
        dones: torch.Tensor,
        extras: dict[str, torch.Tensor],
    ) -> None:
        obs_1 = obs[self.indices_1]
        obs_2 = obs[self.indices_2]
        rewards_1, rewards_2 = rewards[self.indices_1], rewards[self.indices_2]
        dones_1, dones_2 = dones[self.indices_1], dones[self.indices_2]

        self.policy.update_normalization(obs_1)
        self.policy_2.update_normalization(obs_2)
        self.transition_1.rewards = rewards_1.clone()
        self.transition_2.rewards = rewards_2.clone()
        self.transition_1.dones = dones_1
        self.transition_2.dones = dones_2

        if "time_outs" in extras:
            time_outs_1 = extras["time_outs"][self.indices_1].unsqueeze(1).to(self.device)
            time_outs_2 = extras["time_outs"][self.indices_2].unsqueeze(1).to(self.device)
            self.transition_1.rewards += self.gamma * (self.transition_1.values * time_outs_1).squeeze(1)
            self.transition_2.rewards += self.gamma * (self.transition_2.values * time_outs_2).squeeze(1)

        self.storage_1.add_transitions(self.transition_1)
        self.storage_2.add_transitions(self.transition_2)
        self.transition_1.clear()
        self.transition_2.clear()
        self.policy.reset(dones_1)
        self.policy_2.reset(dones_2)

    def compute_returns(self, obs: TensorDict) -> None:
        values_1 = self.policy.evaluate(obs[self.indices_1]).detach()
        values_2 = self.policy_2.evaluate(obs[self.indices_2]).detach()
        self.storage_1.compute_returns(
            values_1, self.gamma, self.lam, normalize_advantage=not self.normalize_advantage_per_mini_batch
        )
        self.storage_2.compute_returns(
            values_2, self.gamma, self.lam, normalize_advantage=not self.normalize_advantage_per_mini_batch
        )

    def update_dropout_masks(self) -> None:
        if hasattr(self.policy, "get_dropout_masks"):
            actor_mask, critic_mask = self.policy.get_dropout_masks()
            self.storage_1.saved_dropout_masks_a = actor_mask.clone() if actor_mask is not None else None
            self.storage_1.saved_dropout_masks_c = critic_mask.clone() if critic_mask is not None else None
        if hasattr(self.policy_2, "get_dropout_masks"):
            actor_mask, critic_mask = self.policy_2.get_dropout_masks()
            self.storage_2.saved_dropout_masks_a = actor_mask.clone() if actor_mask is not None else None
            self.storage_2.saved_dropout_masks_c = critic_mask.clone() if critic_mask is not None else None

    def reset_dropout_masks(self) -> None:
        if hasattr(self.policy, "reset_dropout_masks"):
            self.policy.reset_dropout_masks()
        if hasattr(self.policy_2, "reset_dropout_masks"):
            self.policy_2.reset_dropout_masks()

    def _update_learning_rate(self) -> None:
        if self.schedule == "fixed":
            return
        progress = self._iteration / self._max_iterations
        if self.schedule == "linear":
            decay_progress = min(1.0, progress / 0.33)
            self.learning_rate = self.max_learning_rate - decay_progress * (
                self.max_learning_rate - self.min_learning_rate
            )
        elif self.schedule == "cosine":
            self.learning_rate = self.min_learning_rate + 0.5 * (self.max_learning_rate - self.min_learning_rate) * (
                1.0 + math.cos(math.pi * progress)
            )
        elif self.schedule == "exponential":
            self.learning_rate = self.min_learning_rate + (self.max_learning_rate - self.min_learning_rate) * math.exp(
                -5.0 * progress
            )
        else:
            raise ValueError(f"Unsupported MDPO learning-rate schedule: {self.schedule}")
        for optimizer in (self.optimizer_1, self.optimizer_2):
            for param_group in optimizer.param_groups:
                param_group["lr"] = self.learning_rate

    def _policy_loss(
        self,
        actions_log_prob: torch.Tensor,
        old_actions_log_prob: torch.Tensor,
        advantages: torch.Tensor,
        value_batch: torch.Tensor,
        target_values: torch.Tensor,
        returns: torch.Tensor,
        entropy: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        ratio = torch.exp(actions_log_prob - old_actions_log_prob.squeeze(-1))
        advantages = advantages.squeeze(-1)
        surrogate_loss = torch.maximum(
            -advantages * ratio,
            -advantages * ratio.clamp(1.0 - self.clip_param, 1.0 + self.clip_param),
        ).mean()

        if self.use_clipped_value_loss:
            value_clipped = target_values + (value_batch - target_values).clamp(
                -self.value_clip_param, self.value_clip_param
            )
            value_loss = torch.maximum(
                (value_batch - returns).square(),
                (value_clipped - returns).square(),
            ).mean()
        else:
            value_loss = (returns - value_batch).square().mean()
        total = surrogate_loss + self.value_loss_coef * value_loss - self.entropy_coef * entropy.mean()
        return surrogate_loss, value_loss, total

    @staticmethod
    def _forward_policy(policy, obs, hidden_states, masks, dropout_masks):
        actor_kwargs = {"masks": masks, "hidden_state": hidden_states[0]}
        critic_kwargs = {"masks": masks, "hidden_state": hidden_states[1]}
        if dropout_masks[0] is not None:
            actor_kwargs["dropout_masks"] = dropout_masks[0]
        if dropout_masks[1] is not None:
            critic_kwargs["dropout_masks"] = dropout_masks[1]
        policy.act(obs, **actor_kwargs)
        values = policy.evaluate(obs, **critic_kwargs)
        return values, policy.action_mean, policy.action_std, policy.entropy

    def update(self) -> dict[str, float]:
        self._update_learning_rate()
        mean_value_loss = 0.0
        mean_surrogate_loss = 0.0
        mean_distillation_loss = 0.0
        mean_entropy = 0.0

        generator_1 = (
            self.storage_1.recurrent_mini_batch_generator(self.num_mini_batches, self.num_learning_epochs)
            if self.policy.is_recurrent
            else self.storage_1.mini_batch_generator(self.num_mini_batches, self.num_learning_epochs)
        )
        generator_2 = (
            self.storage_2.recurrent_mini_batch_generator(self.num_mini_batches, self.num_learning_epochs)
            if self.policy_2.is_recurrent
            else self.storage_2.mini_batch_generator(self.num_mini_batches, self.num_learning_epochs)
        )

        for batch_1, batch_2 in zip(generator_1, generator_2):
            (
                obs_1,
                actions_1,
                target_values_1,
                advantages_1,
                returns_1,
                old_log_prob_1,
                _old_mu_1,
                _old_sigma_1,
                hidden_1,
                masks_1,
                dropout_a_1,
                dropout_c_1,
            ) = batch_1
            (
                obs_2,
                actions_2,
                target_values_2,
                advantages_2,
                returns_2,
                old_log_prob_2,
                _old_mu_2,
                _old_sigma_2,
                hidden_2,
                masks_2,
                dropout_a_2,
                dropout_c_2,
            ) = batch_2

            values_1, mu_1, sigma_1, entropy_1 = self._forward_policy(
                self.policy, obs_1, hidden_1, masks_1, (dropout_a_1, dropout_c_1)
            )
            log_prob_1 = self.policy.get_actions_log_prob(actions_1)
            values_2, mu_2, sigma_2, entropy_2 = self._forward_policy(
                self.policy_2, obs_2, hidden_2, masks_2, (dropout_a_2, dropout_c_2)
            )
            log_prob_2 = self.policy_2.get_actions_log_prob(actions_2)

            if self.normalize_advantage_per_mini_batch:
                with torch.no_grad():
                    advantages_1 = (advantages_1 - advantages_1.mean()) / (advantages_1.std() + EPSILON)
                    advantages_2 = (advantages_2 - advantages_2.mean()) / (advantages_2.std() + EPSILON)

            surrogate_1, value_loss_1, ppo_loss_1 = self._policy_loss(
                log_prob_1, old_log_prob_1, advantages_1, values_1, target_values_1, returns_1, entropy_1
            )
            surrogate_2, value_loss_2, ppo_loss_2 = self._policy_loss(
                log_prob_2, old_log_prob_2, advantages_2, values_2, target_values_2, returns_2, entropy_2
            )

            # Cross-policy recurrent states are not available for the other half of the
            # environments. Replay the teacher from zero state instead of incorrectly
            # feeding the student's hidden state into the teacher network.
            teacher_hidden_1 = (_zero_hidden_state(hidden_1[0]), _zero_hidden_state(hidden_1[1]))
            teacher_hidden_2 = (_zero_hidden_state(hidden_2[0]), _zero_hidden_state(hidden_2[1]))
            self._forward_policy(self.policy_2, obs_1, teacher_hidden_1, masks_1, (dropout_a_2, dropout_c_2))
            teacher_mu_1, teacher_sigma_1 = self.policy_2.action_mean, self.policy_2.action_std
            self._forward_policy(self.policy, obs_2, teacher_hidden_2, masks_2, (dropout_a_1, dropout_c_1))
            teacher_mu_2, teacher_sigma_2 = self.policy.action_mean, self.policy.action_std

            distill_1 = _kl_gaussian(teacher_mu_1, teacher_sigma_1, mu_1, sigma_1).mean()
            distill_2 = _kl_gaussian(teacher_mu_2, teacher_sigma_2, mu_2, sigma_2).mean()
            total_loss = 0.5 * (ppo_loss_1 + self.distill_coef * distill_1 + ppo_loss_2 + self.distill_coef * distill_2)

            self.optimizer_1.zero_grad(set_to_none=True)
            self.optimizer_2.zero_grad(set_to_none=True)
            total_loss.backward()
            if self.is_multi_gpu:
                self.reduce_parameters()
            for policy in (self.policy, self.policy_2):
                if hasattr(policy, "get_actor_parameters") and hasattr(policy, "get_critic_parameters"):
                    nn.utils.clip_grad_norm_(policy.get_actor_parameters(), self.max_grad_norm)
                    nn.utils.clip_grad_norm_(policy.get_critic_parameters(), self.max_grad_norm)
                else:
                    nn.utils.clip_grad_norm_(policy.parameters(), self.max_grad_norm)
            self.optimizer_1.step()
            self.optimizer_2.step()

            mean_value_loss += 0.5 * (value_loss_1.item() + value_loss_2.item())
            mean_surrogate_loss += 0.5 * (surrogate_1.item() + surrogate_2.item())
            mean_distillation_loss += 0.5 * (distill_1.item() + distill_2.item())
            mean_entropy += 0.5 * (entropy_1.mean().item() + entropy_2.mean().item())

        updates = self.num_learning_epochs * self.num_mini_batches
        self.storage_1.clear()
        self.storage_2.clear()
        return {
            "value_function": mean_value_loss / updates,
            "surrogate": mean_surrogate_loss / updates,
            "distillation_kl": mean_distillation_loss / updates,
            "entropy": mean_entropy / updates,
        }

    def get_extra_checkpoint_state(self) -> dict:
        """Return the secondary policy/optimizer state for runner checkpoints."""
        return {
            "model_state_dict_2": self.policy_2.state_dict(),
            "optimizer_state_dict_2": self.optimizer_2.state_dict(),
        }

    def load_extra_checkpoint_state(self, checkpoint: dict, load_optimizer: bool = True) -> None:
        """Restore policy two, accepting legacy single-policy MDPO checkpoints."""
        strict = not any(key in checkpoint for key in ("obs_norm_state_dict", "critic_obs_norm_state_dict"))
        if "model_state_dict_2" in checkpoint:
            self.policy_2.load_state_dict(checkpoint["model_state_dict_2"], strict=strict)
        else:
            warnings.warn(
                "Legacy MDPO checkpoint has no second policy; initializing policy two from policy one.",
                stacklevel=2,
            )
            self.policy_2.load_state_dict(checkpoint["model_state_dict"], strict=strict)
        if load_optimizer:
            if "optimizer_state_dict_2" in checkpoint:
                self.optimizer_2.load_state_dict(checkpoint["optimizer_state_dict_2"])
            elif "optimizer_state_dict" in checkpoint:
                self.optimizer_2.load_state_dict(checkpoint["optimizer_state_dict"])

    def broadcast_parameters(self) -> None:
        states = [self.policy.state_dict(), self.policy_2.state_dict()]
        torch.distributed.broadcast_object_list(states, src=0)
        self.policy.load_state_dict(states[0])
        self.policy_2.load_state_dict(states[1])

    def reduce_parameters(self) -> None:
        parameters = list(chain(self.policy.parameters(), self.policy_2.parameters()))
        gradients = [parameter.grad.view(-1) for parameter in parameters if parameter.grad is not None]
        if not gradients:
            return
        flat_gradients = torch.cat(gradients)
        torch.distributed.all_reduce(flat_gradients, op=torch.distributed.ReduceOp.SUM)
        flat_gradients /= self.gpu_world_size
        offset = 0
        for parameter in parameters:
            if parameter.grad is None:
                continue
            size = parameter.numel()
            parameter.grad.copy_(flat_gradients[offset : offset + size].view_as(parameter.grad))
            offset += size
