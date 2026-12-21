from __future__ import annotations

import torch
from collections.abc import Sequence
from typing import TYPE_CHECKING



from ..grouped_ray_caster import GroupedRayCasterCamera
from .noisy_camera import NoisyCameraMixin
from isaaclab_nav_task.navigation.utils.noise.self_mesh_depth import SelfMeshDepthNoise

if TYPE_CHECKING:
    from .noisy_grouped_raycaster_camera_cfg import NoisyGroupedRayCasterCameraCfg


class NoisyGroupedRayCasterCamera(NoisyCameraMixin, GroupedRayCasterCamera):
    cfg: NoisyGroupedRayCasterCameraCfg

    def _initialize_impl(self):
        if self.cfg.self_mesh_noise is not None:
            if self.cfg.data_types != ["distance_to_image_plane"]:
                raise ValueError("self_mesh_noise supports only distance_to_image_plane.")
            norm = self.cfg.noise_pipeline.get('depth_normalization')
            post = self.cfg.self_mesh_noise
            if norm is None or tuple(norm.depth_range) != (post.near_clip, post.far_clip):
                raise ValueError('Postprocess near/far clip must match depth_normalization.depth_range.')
            self.cfg.enable_mesh_segmentation = True
        super()._initialize_impl()  # type: ignore
        self.mesh_noise = None
        if self.cfg.self_mesh_noise is not None:
            self.mesh_noise = SelfMeshDepthNoise(
                self.cfg.self_mesh_noise, self.num_instances, self.image_shape,
                self.device, update_period_s=self.cfg.update_period,
            )
            original = self._data.output["distance_to_image_plane"]
            for name in ['mesh_corrupted_depth', 'depth_pre_inpaint', 'depth_inpainted', 'mesh_augmented_depth']:
                self._data.output[name] = original.clone()
            for name in ['depth_sensor_invalid_mask', 'mesh_random_invalid_mask', 'mesh_inpaint_mask', 'mesh_unfilled_mask']:
                self._data.output[name] = torch.zeros_like(original, dtype=torch.bool)
            print(f'[DEPTH] Mesh augmentation: fill={self.cfg.self_mesh_noise.fill_method}, '
                  f'invalid<{self.cfg.self_mesh_noise.invalid_below_m} m, '
                  f'min_distance={self.cfg.min_distance}, '
                  f'apply_probability={self.cfg.self_mesh_noise.apply_probability}, '
                  f'hold frames={self.mesh_noise.hold_frames_range}')
        self.build_noise_pipeline()
        self.build_history_buffers()

    """
    Operations
    """

    def reset(self, env_ids: Sequence[int] | None = None):
        """Reset the sensor and noise pipeline."""
        super().reset(env_ids)
        self.reset_noise_pipeline(env_ids)
        self.reset_history_buffers(env_ids)
        if getattr(self, "mesh_noise", None) is not None:
            self.mesh_noise.reset(env_ids)

    """
    Implementation
    """

    def _update_buffers_impl(self, env_ids: Sequence[int]):
        """Fills the buffers of the sensor data."""

        super()._update_buffers_impl(env_ids)
        if self.mesh_noise is None:
            self.apply_noise_pipeline_to_all_data_types(env_ids)
        else:
            raw = self._data.output["distance_to_image_plane"][env_ids]
            # A ray miss is an invalid measurement, not a valid 1e6 m sample.
            source = torch.where(self._data.output['hit_mesh_id'][env_ids] < 0, torch.zeros_like(raw), raw)
            preblur, corrupted, mask, unresolved = self.mesh_noise(
                source, self._data.output["self_mask"][env_ids], env_ids,
            )
            for name, value in [
                ('mesh_corrupted_depth', corrupted), ('depth_pre_inpaint', self.mesh_noise.last_pre_inpaint),
                ('depth_inpainted', self.mesh_noise.last_inpainted), ('mesh_augmented_depth', preblur),
                ('depth_sensor_invalid_mask', self.mesh_noise.last_sensor_invalid_mask),
                ('mesh_random_invalid_mask', self.mesh_noise.last_random_mask),
                ('mesh_inpaint_mask', mask), ('mesh_unfilled_mask', unresolved),
            ]:
                self._data.output[name][env_ids] = value
            self._data.output["distance_to_image_plane_noised"][env_ids] = self.apply_noise_pipeline(preblur, env_ids)
        self.update_history_buffers(env_ids)
