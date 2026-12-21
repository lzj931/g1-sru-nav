from __future__ import annotations

import inspect
import torch
from collections.abc import Sequence

from isaaclab.utils import string_to_callable

from isaaclab_nav_task.navigation.utils.buffers import AsyncCircularBuffer
from isaaclab_nav_task.navigation.utils.noise import ImageNoiseCfg


class NoisyCameraMixin:
    """Mixin that adds an ordered image-noise pipeline and optional output history."""

    def build_noise_pipeline(self):
        self.noise_pipeline: Sequence[ImageNoiseCfg] | list[ImageNoiseCfg] = []

        for _, noise_cfg in self.cfg.noise_pipeline.items():  # type: ignore[attr-defined]
            if not isinstance(noise_cfg, ImageNoiseCfg):
                raise ValueError(f"Invalid image noise configuration: {noise_cfg}")
            noise_cfg.device = self.device
            if isinstance(noise_cfg.func, str):
                noise_cfg.func = string_to_callable(noise_cfg.func)
            if inspect.isclass(noise_cfg.func):
                noise_cfg.func = noise_cfg.func(noise_cfg, num_envs=self.num_instances, device=self.device)
            self.noise_pipeline.append(noise_cfg)

        for data_type in self.cfg.data_types:  # type: ignore[attr-defined]
            self._data.output[f"{data_type}_noised"] = self.apply_noise_pipeline(
                self._data.output[data_type], env_ids=self._ALL_INDICES
            )

    def apply_noise_pipeline(self, data: torch.Tensor, env_ids: torch.Tensor | Sequence[int]) -> torch.Tensor:
        if self.noise_pipeline is None:
            raise RuntimeError("Noise sequence not built. Call build_noise_pipeline() first.")
        data = data.clone()
        for noise_cfg in self.noise_pipeline:
            data = noise_cfg.func(data, noise_cfg, env_ids)  # type: ignore[misc]
        return data

    def apply_noise_pipeline_to_all_data_types(self, env_ids: torch.Tensor | Sequence[int]):
        for data_type in self.cfg.data_types:  # type: ignore[attr-defined]
            self._data.output[f"{data_type}_noised"][env_ids] = self.apply_noise_pipeline(
                self._data.output[data_type][env_ids], env_ids=env_ids
            )

    def reset_noise_pipeline(self, env_ids: Sequence[int] | None = None):
        if self.noise_pipeline is None:
            raise RuntimeError("Noise sequence not built. Call build_noise_pipeline() first.")
        for noise_cfg in self.noise_pipeline:
            if hasattr(noise_cfg.func, "reset"):
                noise_cfg.func.reset(env_ids)

    def build_history_buffers(self):
        self.output_history_buffers: dict[str, AsyncCircularBuffer] = {}
        for data_type, history_length in self.cfg.data_histories.items():  # type: ignore[attr-defined]
            self.output_history_buffers[data_type] = AsyncCircularBuffer(
                history_length, self.num_instances, self.device
            )
            data_shape = self._data.output[data_type].shape
            self._data.output[f"{data_type}_history"] = torch.zeros(
                (data_shape[0], history_length, *data_shape[1:]), device=self.device
            )

    def update_history_buffers(self, env_ids: torch.Tensor | Sequence[int]):
        for data_type in self.cfg.data_histories.keys():  # type: ignore[attr-defined]
            self.output_history_buffers[data_type].append(self._data.output[data_type][env_ids], env_ids)
            self._data.output[f"{data_type}_history"][env_ids] = self.output_history_buffers[data_type].__getitem__(
                batch_ids=env_ids
            )

    def reset_history_buffers(self, env_ids: torch.Tensor | Sequence[int]):
        for data_type in self.cfg.data_histories.keys():  # type: ignore[attr-defined]
            self.output_history_buffers[data_type].reset(env_ids)
