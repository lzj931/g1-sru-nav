"""Body-local domain randomization with selectable depth inpainting.

Default filling stays on the GPU. Optional OpenCV NS is a CPU reference backend.
Random corruption and every-frame invalid-depth handling have separate masks.
"""
from dataclasses import dataclass
import math

import torch
import torch.nn.functional as F


@dataclass
class SelfMeshDepthNoiseCfg:
    apply_probability: float = 0.8
    dropout_probability_range: tuple[float, float] = (0.2, 0.5)
    edge_dropout_probability: float = 0.25
    edge_grow_probability: float = 0.12
    surface_bias_m: float = 0.01
    block_size_px: int = 3
    hold_frames_range: tuple[int, int] = (2, 4)
    hold_duration_s: tuple[float, float] | None = (0.2, 0.4)
    invalid_below_m: float = 0.2
    fill_method: str = 'neighbor'
    fill_iterations: int = 8
    inpaint_radius_px: float = 3.0
    inpaint_workers: int = 8
    near_clip: float = 0.2
    far_clip: float = 2.0
    quantize_mm: bool = False
    seed: int = 42


class SelfMeshDepthNoise:
    """Random artifacts stay within self meshes and a one-pixel boundary band.

    Fixed validity handling applies to the whole frame. Fields persist in image
    coordinates and intersect the current self mask.
    Validity is checked even during segments without random corruption. Both
    fill backends use the same mask and residual handling; no clean-image oracle
    is used to repair unresolved holes. Raw inputs are never mutated.
    """

    def __init__(self, cfg, num_envs, image_shape, device, update_period_s=0.1):
        low, high = cfg.dropout_probability_range
        if not 0 <= low <= high <= 1:
            raise ValueError('dropout_probability_range must lie in [0, 1].')
        if any(not 0 <= p <= 1 for p in [cfg.apply_probability, cfg.edge_dropout_probability, cfg.edge_grow_probability]):
            raise ValueError('Artifact probabilities must lie in [0, 1].')
        if cfg.block_size_px < 1 or cfg.hold_frames_range[0] < 1 or cfg.hold_frames_range[1] < cfg.hold_frames_range[0]:
            raise ValueError('Block size and hold intervals must be positive.')
        if not math.isfinite(cfg.surface_bias_m) or cfg.surface_bias_m < 0:
            raise ValueError('Bias must be finite and nonnegative.')
        if cfg.fill_method not in ('neighbor', 'opencv_ns'):
            raise ValueError('fill_method must be neighbor or opencv_ns.')
        if cfg.fill_iterations < 1 or not (0 < cfg.invalid_below_m < float('inf')):
            raise ValueError('Fill iterations and invalid threshold must be positive.')
        if not (0 < cfg.near_clip < cfg.far_clip < float('inf')):
            raise ValueError('Expected finite 0 < near_clip < far_clip.')
        if not (0 < cfg.inpaint_radius_px < float('inf')) or not isinstance(cfg.inpaint_workers, int) or cfg.inpaint_workers < 1:
            raise ValueError('NS radius and worker count must be positive.')
        self.hold_frames_range = cfg.hold_frames_range
        if cfg.hold_duration_s is not None:
            low, high = cfg.hold_duration_s
            if not (0 < low <= high and math.isfinite(high) and 0 < update_period_s < float('inf')):
                raise ValueError('Hold duration and sensor update period must be finite and positive.')
            self.hold_frames_range = tuple(max(1, math.ceil(t / update_period_s - 1e-8)) for t in (low, high))
        self.cfg, self.num_envs, self.device = cfg, num_envs, torch.device(device)
        self.height, self.width = image_shape
        grid_h = (self.height + cfg.block_size_px - 1) // cfg.block_size_px
        grid_w = (self.width + cfg.block_size_px - 1) // cfg.block_size_px
        self.fields = torch.zeros((num_envs, 4, grid_h, grid_w), device=device)
        self.ttl = torch.zeros(num_envs, dtype=torch.long, device=device)
        self.active = torch.zeros(num_envs, dtype=torch.bool, device=device)
        self.dropout = torch.zeros(num_envs, device=device)
        self.generator = torch.Generator(device=device).manual_seed(cfg.seed)
        self.ns_inpaint = None
        if cfg.fill_method == 'opencv_ns':
            from .depth_inpaint_ns import OpenCVNSInpaint
            self.ns_inpaint = OpenCVNSInpaint(cfg.inpaint_radius_px, cfg.inpaint_workers)

    def close(self):
        if self.ns_inpaint is not None:
            self.ns_inpaint.close()

    @staticmethod
    def _quantize_mm(z):
        return (z * 1000.).clamp(0., 65535.).round() * 0.001

    def reset(self, env_ids=None):
        self.ttl[slice(None) if env_ids is None else env_ids] = 0

    def _refresh(self, ids):
        refresh_ids = ids[self.ttl[ids] <= 0]
        n = len(refresh_ids)
        if n:
            self.fields[refresh_ids] = torch.rand((n, *self.fields.shape[1:]), device=self.device, generator=self.generator)
            self.active[refresh_ids] = torch.rand(n, device=self.device, generator=self.generator) < self.cfg.apply_probability
            low, high = self.cfg.dropout_probability_range
            self.dropout[refresh_ids] = low + (high - low) * torch.rand(n, device=self.device, generator=self.generator)
            low, high = self.hold_frames_range
            self.ttl[refresh_ids] = torch.randint(low, high + 1, (n,), device=self.device, generator=self.generator)
        self.ttl[ids] -= 1

    @torch.no_grad()
    def __call__(self, depth, self_mask, env_ids):
        expected = (len(env_ids), self.height, self.width, 1)
        if tuple(depth.shape) != expected or tuple(self_mask.shape) != expected:
            raise ValueError(f'Expected depth/self mask shape {expected}.')
        ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
        self._refresh(ids)
        z = torch.nan_to_num(depth.permute(0, 3, 1, 2), nan=0., posinf=0., neginf=0.).clone()
        mask = self_mask.permute(0, 3, 1, 2).bool() & torch.isfinite(z) & (z > 0)
        fields = F.interpolate(self.fields[ids], size=(self.height, self.width), mode='nearest')
        active = self.active[ids, None, None, None]
        boundary = mask & (F.max_pool2d((~mask).float(), 3, stride=1, padding=1) > 0)
        outer_band = (F.max_pool2d(mask.float(), 3, stride=1, padding=1) > 0) & ~mask

        # Sparse foreground growth models mixed/extra pixels at the silhouette.
        near_self = -F.max_pool2d(-torch.where(mask, z, torch.full_like(z, float('inf'))), 3, stride=1, padding=1)
        grow = outer_band & active & (fields[:, 2:3] < self.cfg.edge_grow_probability) & torch.isfinite(near_self)
        z = torch.where(grow, near_self, z)
        z = torch.where(mask & active, (z + (2 * fields[:, 3:4] - 1) * self.cfg.surface_bias_m).clamp_min(0.001), z)
        random_holes = active & mask & (
            (fields[:, 0:1] < self.dropout[ids, None, None, None])
            | (boundary & (fields[:, 1:2] < self.cfg.edge_dropout_probability))
        )
        if self.cfg.quantize_mm:
            z = self._quantize_mm(z)
        # Independent of random activity AND mesh membership, including grown
        # boundary pixels. Far terrain remains valid until final normalization.
        sensor_invalid = z < self.cfg.invalid_below_m
        holes = sensor_invalid | random_holes
        pre_inpaint = torch.where(random_holes, torch.zeros_like(z), z)
        corrupted = torch.where(holes, torch.zeros_like(z), z)
        if self.ns_inpaint is not None:
            filled = self.ns_inpaint(pre_inpaint, holes)
        else:
            filled = corrupted.clone()
            valid = ~holes
            for _ in range(self.cfg.fill_iterations):
                weights = F.avg_pool2d(valid.float(), 3, stride=1, padding=1)
                values = F.avg_pool2d(torch.where(valid, filled, torch.zeros_like(filled)), 3, stride=1, padding=1)
                can_fill = ~valid & (weights > 0)
                filled = torch.where(can_fill, values / weights.clamp_min(1e-8), filled)
                valid |= can_fill
            filled = torch.where(valid, filled, torch.zeros_like(filled))
        if self.cfg.quantize_mm:
            filled = self._quantize_mm(torch.nan_to_num(filled, nan=0., posinf=0., neginf=0.))
        unresolved = ~torch.isfinite(filled) | (filled <= 0.)
        # Match narrow deployment's pre-blur residual handling. Never restore
        # the clean mesh where the sensor/augmentation could not produce depth.
        preblur = torch.where(unresolved, torch.full_like(filled, self.cfg.far_clip), filled)
        preblur = preblur.clamp_min(self.cfg.near_clip)
        nhwc = lambda value: value.permute(0, 2, 3, 1).contiguous()
        self.last_random_mask = nhwc(random_holes)
        self.last_sensor_invalid_mask = nhwc(sensor_invalid)
        self.last_pre_inpaint = nhwc(pre_inpaint)
        self.last_inpainted = nhwc(filled)
        return tuple(nhwc(value) for value in [preblur, corrupted, holes, unresolved])
