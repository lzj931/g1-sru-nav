# Copyright (c) 2021-2026, ETH Zurich and NVIDIA CORPORATION
# Created by Fan Yang, ETH Zurich 2025
# SPDX-License-Identifier: BSD-3-Clause

"""Symmetric Policy Optimization on top of the RSL-RL 3.1 rollout API."""

from __future__ import annotations

import torch
import torch.nn as nn

from .ppo import PPO


class SPO(PPO):
    """PPO-compatible implementation of the SPO surrogate objective."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        if self.rnd is not None or self.symmetry is not None:
            raise NotImplementedError("SPO currently does not support RND or symmetry augmentation.")
        self.original_learning_rate = self.learning_rate
        self._iteration = 0
        self._max_iterations = 1

    def set_iteration(self, iteration: int, max_iterations: int) -> None:
        self._iteration = iteration
        self._max_iterations = max(1, max_iterations)

    def update(self) -> dict[str, float]:
        mean_value_loss = 0.0
        mean_surrogate_loss = 0.0
        mean_entropy = 0.0

        if self.policy.is_recurrent:
            generator = self.storage.recurrent_mini_batch_generator(self.num_mini_batches, self.num_learning_epochs)
        else:
            generator = self.storage.mini_batch_generator(self.num_mini_batches, self.num_learning_epochs)

        if self.schedule in {"linear", "adaptive"}:
            fraction = max(0.0, 1.0 - self._iteration / self._max_iterations)
            self.learning_rate = self.original_learning_rate * fraction
            for param_group in self.optimizer.param_groups:
                param_group["lr"] = self.learning_rate
        elif self.schedule != "fixed":
            raise ValueError(f"Unsupported SPO schedule: {self.schedule}")

        for (
            obs_batch,
            actions_batch,
            target_values_batch,
            advantages_batch,
            returns_batch,
            old_actions_log_prob_batch,
            _old_mu_batch,
            _old_sigma_batch,
            hidden_states_batch,
            masks_batch,
            dropout_masks_a,
            dropout_masks_c,
        ) in generator:
            actor_kwargs = {"masks": masks_batch, "hidden_state": hidden_states_batch[0]}
            critic_kwargs = {"masks": masks_batch, "hidden_state": hidden_states_batch[1]}
            if dropout_masks_a is not None:
                actor_kwargs["dropout_masks"] = dropout_masks_a
            if dropout_masks_c is not None:
                critic_kwargs["dropout_masks"] = dropout_masks_c

            self.policy.act(obs_batch, **actor_kwargs)
            actions_log_prob_batch = self.policy.get_actions_log_prob(actions_batch)
            value_batch = self.policy.evaluate(obs_batch, **critic_kwargs)
            entropy_batch = self.policy.entropy

            if self.normalize_advantage_per_mini_batch:
                with torch.no_grad():
                    advantages_batch = (advantages_batch - advantages_batch.mean()) / (advantages_batch.std() + 1e-8)

            ratio = torch.exp(actions_log_prob_batch - old_actions_log_prob_batch.squeeze(-1))
            advantages = advantages_batch.squeeze(-1)
            surrogate_loss = -(
                advantages * ratio - advantages.abs() * (ratio - 1.0).square() / (2.0 * self.clip_param)
            ).mean()

            if self.use_clipped_value_loss:
                value_clipped = target_values_batch + (value_batch - target_values_batch).clamp(
                    -self.value_clip_param, self.value_clip_param
                )
                value_loss = torch.maximum(
                    (value_batch - returns_batch).square(),
                    (value_clipped - returns_batch).square(),
                ).mean()
            else:
                value_loss = (returns_batch - value_batch).square().mean()

            loss = surrogate_loss + self.value_loss_coef * value_loss - self.entropy_coef * entropy_batch.mean()

            self.optimizer.zero_grad()
            loss.backward()
            if self.is_multi_gpu:
                self.reduce_parameters()
            if hasattr(self.policy, "get_actor_parameters") and hasattr(self.policy, "get_critic_parameters"):
                nn.utils.clip_grad_norm_(self.policy.get_actor_parameters(), self.max_grad_norm)
                nn.utils.clip_grad_norm_(self.policy.get_critic_parameters(), self.max_grad_norm)
            else:
                nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
            self.optimizer.step()

            mean_value_loss += value_loss.item()
            mean_surrogate_loss += surrogate_loss.item()
            mean_entropy += entropy_batch.mean().item()

        num_updates = self.num_learning_epochs * self.num_mini_batches
        self.storage.clear()
        return {
            "value_function": mean_value_loss / num_updates,
            "surrogate": mean_surrogate_loss / num_updates,
            "entropy": mean_entropy / num_updates,
        }
