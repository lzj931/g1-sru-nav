"""Metric camera observations for the optional G1 arm sweep, independent of the map.

Store points in a common odometry frame *at capture*, before the actor's camera
delay. Only previously delivered observations are exposed to the action filter.
The simulator supplies camera poses and robot FK; a real adapter needs calibrated,
time-aligned camera odometry and joints. The short memory assumes static objects.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


HEAD = 'raycast_camera'
WAIST = 'waist_depth_camera'
_GRID = {HEAD: (8, 8), WAIST: (8, 4)}
_HISTORY = 4
_MAX_AGE_S = 1.0
_FAR = 1000.0
_HAND_PRIORITY_M = .30


def _rotate(q, points):
    """Apply a unit wxyz quaternion per batch, leaving all point axes intact."""
    q = q[:, None, :]
    cross = 2 * torch.linalg.cross(q[..., 1:], points)
    return points + q[..., :1] * cross + torch.linalg.cross(q[..., 1:], cross)


def _pose_ok(pos, quat):
    return torch.isfinite(pos).all(-1) & ((quat.norm(dim=-1) - 1).abs() < 1e-3)


def _waist_self_mask(points_w, robot, arms=None):
    """Reject near-skin returns, not the much larger collision warning volume."""
    from .g1_upper_fk import arm_nodes_from_joints

    if arms is None:
        arms = arm_nodes_from_joints(robot)
    # A 13 cm segment and 6.8 cm radius enclose the measured rubber-hand
    # mesh about the wrist's +X axis (max vertex distance 6.704 cm). The FK
    # hand node is the centre 10 cm from the wrist, not the end of the hand.
    wrist = arms[:, :, 2]
    hand = wrist + 1.3 * (arms[:, :, 3] - wrist)
    arm_ends = torch.cat((arms[:, :, 1:3], hand[:, :, None]), 2)
    # A straight hip-pitch to knee capsule misses the offset hip motors.
    # Their returns would persist as static obstacles in the depth history.
    legs = [robot.body_names.index(f'{side}_{joint}_link') for side in ('left', 'right')
            for joint in ('hip_pitch', 'hip_roll', 'hip_yaw', 'knee', 'ankle_roll')]
    legs = robot.data.body_link_pos_w[:, legs].reshape(-1, 2, 5, 3)
    starts = torch.cat((arms[:, :, :-1], legs[:, :, :-1]), dim=2).flatten(1, 2)
    ends = torch.cat((arm_ends, legs[:, :, 1:]), dim=2).flatten(1, 2)
    radii = points_w.new_tensor([.058, .048, .068, .085, .085, .085, .065] * 2)
    finite = torch.isfinite(starts).all(dim=(1, 2)) & torch.isfinite(ends).all(dim=(1, 2))
    return _inside_capsules(points_w, starts, ends, radii) | ~finite[:, None]


def _inside_capsules(points, starts, ends, radii):
    delta = (ends - starts)[:, None]
    relative = points[:, :, None] - starts[:, None]
    along = ((relative * delta).sum(-1) / delta.square().sum(-1).clamp_min(1e-9)).clamp(0, 1)
    residual = relative - along[..., None] * delta
    return (residual.square().sum(-1) <= radii.square()).any(-1)


def _sample_depth(sensor, name, depth, robot, *, guard=False):
    """Native pixel rays, axial metric depth and the pose of that exact image."""
    data = sensor.data
    pos, quat = data.pos_w, data.quat_w_world
    batch, (rows, cols) = pos.shape[0], _GRID[name]
    h, w = sensor.image_shape
    z = depth.reshape(batch, 1, h, w)
    usable = torch.isfinite(z) & (z >= .2) & (z < (3.0 if name == HEAD else 2.0))
    valid = _pose_ok(pos, quat) & _pose_ok(robot.data.root_link_pos_w, robot.data.root_link_quat_w)
    valid &= usable.flatten(1).sum(1) >= max(1, h * w // 100)
    # Keep the closest return from each sub-tile, then use the nearest of four
    # that survives floor / self filtering. Do not interpolate across occlusions.
    nearest, pixels = F.adaptive_max_pool2d(torch.where(usable, -z, -torch.inf),
                                             (rows * 2, cols * 2), return_indices=True)
    axial = -nearest.flatten(1)
    rays = sensor.ray_directions.gather(1, pixels.flatten(1)[..., None].expand(-1, -1, 3))
    # Isaac Lab pinhole rays are unit-length, +X forward. Depth is NOT ray range.
    xyz = rays * (axial / rays[..., 0].clamp_min(1e-6))[..., None]
    world = pos[:, None] + _rotate(quat, xyz)
    height = world[..., 2] - robot.data.root_link_pos_w[:, None, 2]
    observed = torch.isfinite(world).all(-1) & (rays[..., 0] > 0)
    arms = None
    if guard:
        from .g1_upper_fk import arm_nodes_from_joints

        arms = arm_nodes_from_joints(robot)
    if name == WAIST:
        # The simulated head sensor only raycasts against external surfaces.
        observed &= ~_waist_self_mask(world, robot, arms)
    valid &= observed.any(-1)
    keep = observed & (height > -.45) & (height < .8)
    priority = -axial
    if guard:
        # A lateral return can be farther from the camera but closer to the
        # wrist or offset hand sphere. Use direct differences in world space
        # to retain centimetre precision even far from the simulation origin.
        centers = arms[:, :, 2:].flatten(1, 2)
        radii = world.new_tensor([.13, .09] * 2)
        distances = torch.cdist(world, centers, compute_mode='donot_use_mm_for_euclid_dist')
        clearance = (distances - radii).amin(-1)
        priority = torch.where(clearance < _HAND_PRIORITY_M, _HAND_PRIORITY_M - clearance, priority)
    priority = torch.where(keep, priority, -torch.inf).view(batch, 1, rows * 2, cols * 2)
    best, indices = F.max_pool2d(priority, 2, return_indices=True)
    chosen = world.gather(1, indices.flatten(1)[..., None].expand(-1, -1, 3))
    return torch.where(torch.isfinite(best.flatten(1))[..., None], chosen, torch.nan), valid


class _History:
    @torch.inference_mode(False)
    def __init__(self, points, max_delay):
        n, count, _ = points.shape
        length = max_delay + _HISTORY
        self.points = points.new_full((n, length, count, 3), torch.nan)
        self.stamps = points.new_full((n, length), -torch.inf, dtype=torch.float64)
        self.indices = torch.arange(n, device=points.device)[:, None]
        self.offsets = torch.arange(_HISTORY, device=points.device)[None]
        self.lag = torch.zeros(n, dtype=torch.long, device=points.device)
        self.slot = -1
        self.step = -1

    def record(self, points, stamp, lag, step):
        self.slot = (self.slot + 1) % self.points.shape[1]
        self.points[:, self.slot] = points
        self.stamps[:, self.slot] = stamp
        self.lag.copy_(lag)
        self.step = step

    def read(self, step, dt):
        slots = (self.slot - self.lag[:, None] - self.offsets) % self.points.shape[1]
        age = step * dt - self.stamps[self.indices, slots]
        seen = (age >= -1e-4) & (age <= _MAX_AGE_S + 1e-4)
        current = seen[:, 0] & (age[:, 0] <= self.lag * dt + dt + 1e-4) & (self.step == step)
        points = self.points[self.indices, slots]
        return torch.where(seen[..., None, None], points, torch.nan).flatten(1, 2), current


@torch.no_grad()
def record_arm_depth(env, name, depth):
    """Call once after the corresponding actor feature push; never push that buffer twice."""
    sensor = env.scene[name]
    guard = getattr(getattr(env, 'cfg', None), 'arm_guard_enabled', False)
    world, valid = _sample_depth(sensor, name, depth, env.scene['robot'], guard=guard)
    manager = env.delay_manager
    if manager.enabled:
        state = manager.get_or_create_depth_delay_buffer(name)
        # Same post-push warm-up rule as DelayBuffer: on reset, the oldest
        # available frame takes the place of any not-yet-existing older frames.
        lag = torch.minimum(state.time_lags, state.buffer._circular_buffer.current_length - 1)
        max_delay = state.max_delay
    else:
        lag = torch.zeros_like(valid, dtype=torch.long)
        max_delay = 0
    if not hasattr(env, '_arm_depth_history'):
        env._arm_depth_history = {}
    if name not in env._arm_depth_history:
        env._arm_depth_history[name] = _History(world, max_delay)
    age = sensor._timestamp - sensor._timestamp_last_update
    # The moving waist self-mask uses current joints. Reject a stale sensor
    # update rather than silently pairing it with an unrelated arm posture.
    valid &= (age >= 0) & (age <= (.025 if name == WAIST else env.step_dt)) & (lag >= 0)
    stamp = torch.where(valid, env.common_step_counter * env.step_dt - age.double(), -torch.inf)
    env._arm_depth_history[name].record(world, stamp, lag, env.common_step_counter)


def reset_arm_obstacles(env, env_ids=None):
    """Discard this episode's points, including frames still in flight."""
    for history in getattr(env, '_arm_depth_history', {}).values():
        history.stamps[slice(None) if env_ids is None else env_ids] = -torch.inf


@torch.no_grad()
def get_arm_obstacles(env):
    """Return [B,384,3] in the current full root frame and [B] dual-frame validity.

    Invalid points are far away. Valid frames do not imply visibility behind a
    surface, outside either FOV or in unobserved portions of a blind spot.
    """
    data = env.scene['robot'].data
    pos, quat = data.root_link_pos_w, data.root_link_quat_w
    histories = getattr(env, '_arm_depth_history', {})
    if not all(name in histories for name in _GRID):
        count = _HISTORY * sum(r * c for r, c in _GRID.values())
        return pos.new_full((len(pos), count, 3), _FAR), pos.new_zeros(len(pos), dtype=torch.bool)
    valid = _pose_ok(pos, quat)
    clouds = []
    for name in _GRID:
        points, fresh = histories[name].read(env.common_step_counter, env.step_dt)
        clouds.append(points)
        valid &= fresh
    inverse = torch.cat((quat[:, :1], -quat[:, 1:]), -1)
    local = _rotate(inverse, torch.cat(clouds, 1) - pos[:, None])
    return torch.where(torch.isfinite(local).all(-1, keepdim=True), local, _FAR), valid
