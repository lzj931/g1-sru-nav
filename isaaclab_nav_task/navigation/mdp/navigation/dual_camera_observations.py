"""Head/waist visual features in a fixed, deployable observation order.

The head feature path is unchanged. Waist depth keeps its full calibrated FOV,
is converted in meters to 40x64, then uses the same frozen visual encoder.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

WAIST_SENSOR = 'waist_depth_camera'
IMAGE_FEATURES = 2560


def prepare_waist_depth(depth: torch.Tensor) -> torch.Tensor:
    """Validity-aware full-frame resize, in meters; never mutate sensor buffers."""
    if depth.ndim == 4 and depth.shape[-1] == 1:
        depth = depth.permute(0, 3, 1, 2)
    elif depth.ndim == 3:
        depth = depth.unsqueeze(1)
    if depth.ndim != 4 or depth.shape[1] != 1:
        raise ValueError('Waist depth must be [B,H,W], [B,H,W,1], or [B,1,H,W].')
    valid = torch.isfinite(depth) & (depth >= .2) & (depth <= 2.)
    clean = torch.where(valid, depth, 0.)
    # Normalize interpolation weights so invalid/far pixels do not become
    # fictitious nearby obstacles. Preserve invalid regions as zero.
    weights = F.interpolate(valid.to(depth.dtype), size=(40,64), mode='bilinear', align_corners=False)
    values = F.interpolate(clean, size=(40,64), mode='bilinear', align_corners=False)
    return torch.where(weights > .999, values / weights.clamp_min(1e-6), 0.)


@torch.no_grad()
def waist_depth_features(env, *, noisy: bool) -> torch.Tensor:
    from isaaclab_nav_task.navigation.mdp import observations as head

    output = env.scene[WAIST_SENSOR].data.output
    # This buffer is metric depth after the original waist camera's body-noise
    # and invalid-depth inpainting, before its normalized locomotion output.
    key = 'mesh_augmented_depth' if noisy and 'mesh_augmented_depth' in output else 'distance_to_image_plane'
    depth = output[key]
    if noisy:
        # Match the existing waist-camera blur in meters. The normalized
        # distance_to_image_plane_noised buffer is NOT a metric encoder input.
        if depth.ndim == 4 and depth.shape[-1] == 1:
            depth = depth.permute(0,3,1,2)
        elif depth.ndim == 3:
            depth = depth.unsqueeze(1)
        coordinate = torch.arange(-1,2,device=depth.device,dtype=depth.dtype)
        kernel = torch.exp(-coordinate.square()/2)
        kernel /= kernel.sum()
        kernel = torch.outer(kernel,kernel).reshape(1,1,3,3)
        depth = F.conv2d(F.pad(depth,(1,1,1,1),mode='reflect'),kernel)
    image = prepare_waist_depth(depth)
    head._ensure_depth_noise_generator_initialized()
    encoder = head.DEPTH_NOISE_GENERATOR.encoder
    if next(encoder.parameters()).device != image.device:
        encoder.to(image.device)
    features = encoder(image).reshape(env.num_envs,-1)
    if features.shape[-1] != IMAGE_FEATURES or not torch.isfinite(features).all():
        raise ValueError('Waist encoder must produce 2560 finite features per environment.')
    if noisy:
        features = env.delay_manager.compute_delayed_depth(features, WAIST_SENSOR)
        if getattr(getattr(env, 'cfg', None), 'arm_sweep_enabled', False):
            from .arm_depth import record_arm_depth
            # Preserve holes and native pixel rays, before filling, blur and resize.
            record_arm_depth(env, WAIST_SENSOR, output.get('mesh_corrupted_depth', output[key]))
    return features


@torch.no_grad()
def dual_depth_actor(env, sensor_cfg) -> torch.Tensor:
    from isaaclab_nav_task.navigation.mdp.observations import depth_image_noisy_delayed
    head = depth_image_noisy_delayed(env,sensor_cfg)
    waist = waist_depth_features(env,noisy=True)
    return torch.cat((head,waist),dim=-1)


@torch.no_grad()
def dual_depth_critic(env, sensor_cfg) -> torch.Tensor:
    from isaaclab_nav_task.navigation.mdp.observations import depth_image_prefect
    head = depth_image_prefect(env,sensor_cfg)
    waist = waist_depth_features(env,noisy=False)
    return torch.cat((head,waist),dim=-1)
