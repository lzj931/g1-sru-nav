"""Shared NumPy/Torch SI-command contract for simple7 training and deployment.

This file has no Isaac/ROS imports. Its deployment copy must be byte-identical.
The actor still outputs raw actions; this controller runs after their SI mapping.
"""
from dataclasses import asdict, dataclass
import math
import numpy as np


@dataclass(frozen=True)
class NavigationContractConfig:
    planar_speed_limit: float = 0.8
    goal_radius: float = 0.3
    speed_tolerance: float = 0.1
    yaw_tolerance: float = math.radians(10.0)
    yaw_rate_tolerance: float = 0.1
    settle_time: float = 0.5
    terminal_yaw_gain: float = 1.5
    terminal_yaw_limit: float = 0.6
    final_yaw_required: bool = True
    position_arrival_only: bool = False
    terminal_yaw_stop_tolerance: float = math.radians(10.0)
    terminal_yaw_restart_tolerance: float = math.radians(10.0)
    terminal_yaw_soft_timeout: float = 2.0
    max_lateral_speed: float = 0.5
    max_yaw_rate: float = 1.57
    goal_height: float = 0.5
    standing_base_height: float = 0.85
    height_tolerance: float = 0.25

    def __post_init__(self):
        for name, value in asdict(self).items():
            if name in ("final_yaw_required", "position_arrival_only"):
                if not isinstance(value, bool):
                    raise ValueError(f"{name} must be boolean")
                continue
            if name == "settle_time" and self.position_arrival_only and value == 0.0 and not isinstance(value, bool):
                continue
            if isinstance(value, bool) or not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and positive")
        if self.terminal_yaw_stop_tolerance > self.terminal_yaw_restart_tolerance:
            raise ValueError("Yaw stop tolerance must not exceed restart tolerance")
        if self.terminal_yaw_limit > self.max_yaw_rate:
            raise ValueError("Terminal yaw limit exceeds the navigation yaw limit")


def optional_yaw_from_xyzw(quaternion):
    """None/all-zero quaternion means absent; identity means a valid yaw of zero."""
    if quaternion is None:
        return None
    q = np.asarray(quaternion, dtype=np.float64)
    if q.shape != (4,) or not np.isfinite(q).all():
        raise ValueError("Goal quaternion must be finite xyzw[4]")
    length = np.linalg.norm(q)
    if length < 1e-8:
        return None
    x, y, z, w = q / length
    return float(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))


def parse_navigation_goal_packet(payload):
    """Validate the local RViz UDP payload without making any network calls."""
    if not isinstance(payload, dict) or payload.get("topic") != "nav_goal":
        raise ValueError("Not a navigation goal packet")
    x, y = float(payload["x"]), float(payload["y"])
    yaw = None if payload.get("yaw") is None else float(payload["yaw"])
    if not np.isfinite([x, y]).all() or (yaw is not None and not math.isfinite(yaw)):
        raise ValueError("Navigation goal coordinates and optional yaw must be finite")
    return x, y, str(payload.get("source", "udp")), yaw


class NavigationContract:
    def __init__(self, num_envs, config=None, *, backend="numpy", device=None):
        self.config = config or NavigationContractConfig()
        self.config.__post_init__()
        if not isinstance(num_envs, int) or isinstance(num_envs, bool) or num_envs < 1:
            raise ValueError("num_envs must be a positive integer")
        self.num_envs, self.backend = num_envs, backend
        if backend == "numpy":
            self.xp, self.device = np, None
            self._zeros = lambda shape, boolean=False: np.zeros(shape, np.bool_ if boolean else np.float32)
        elif backend == "torch":
            import torch
            self.xp, self.device = torch, torch.device(device or "cpu")
            self._zeros = lambda shape, boolean=False: torch.zeros(
                shape, dtype=torch.bool if boolean else torch.float32, device=self.device)
        else:
            raise ValueError("backend must be numpy or torch")
        self.elapsed = self._zeros(num_envs)
        self.active = self._zeros(num_envs, True)
        self.ready = self._zeros(num_envs, True)
        self.yaw_turning = self._zeros(num_envs, True)
        self.terminal_elapsed = self._zeros(num_envs)
        self.last_command = self._zeros((num_envs, 3))

    def _copy(self, value):
        return value.copy() if self.backend == "numpy" else value.clone()

    def _clip(self, value, low, high):
        return np.clip(value, low, high) if self.backend == "numpy" else value.clamp(low, high)

    def _norm(self, value):
        return (np.linalg.norm(value, axis=-1) if self.backend == "numpy"
                else value.norm(dim=-1))

    def _check(self, value, name, shape, *, boolean=False):
        kind = np.ndarray if self.backend == "numpy" else self.xp.Tensor
        if not isinstance(value, kind) or tuple(value.shape) != shape:
            raise ValueError(f"{name} must be a {self.backend} array with shape {shape}")
        expected = np.bool_ if self.backend == "numpy" else self.xp.bool
        if boolean:
            if value.dtype != expected:
                raise ValueError(f"{name} must be boolean")
        else:
            floating = (np.issubdtype(value.dtype, np.floating) if self.backend == "numpy"
                        else value.is_floating_point())
            if not floating:
                raise ValueError(f"{name} must be floating point")
            finite = self.xp.isfinite(value).all()
            if self.backend == "numpy":
                if not finite:
                    raise ValueError(f"{name} must be finite")
            else:
                self.xp._assert_async(finite)
        if self.backend == "torch" and value.device != self.device:
            raise ValueError(f"{name} has an incorrect device")

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        for state in (self.elapsed, self.active, self.ready, self.last_command,
                      self.yaw_turning, self.terminal_elapsed):
            state[ids] = 0

    def goal_conditions(self, distance, yaw, goal_yaw, has_yaw, measured_xy, measured_wz,
                        *, height_ok=None):
        cfg = self.config
        error = self.xp.arctan2(self.xp.sin(goal_yaw - yaw), self.xp.cos(goal_yaw - yaw))
        active = distance <= cfg.goal_radius
        if height_ok is not None:
            active = active & height_ok
        stopped = ((self._norm(measured_xy) <= cfg.speed_tolerance)
                   & (abs(measured_wz) <= cfg.yaw_rate_tolerance))
        aligned = ~has_yaw | (abs(error) <= cfg.yaw_tolerance) | (not cfg.final_yaw_required)
        return active, stopped, aligned, error

    def update(self, nominal, previous, alpha, *, distance, yaw, goal_yaw, has_yaw,
               measured_xy, measured_wz, dt, height_ok=None, stop=None, projector=None):
        if isinstance(dt, bool) or not math.isfinite(dt) or dt <= 0:
            raise ValueError("dt must be finite and positive")
        n = self.num_envs
        for value, name, shape in ((nominal, "nominal", (n, 3)), (previous, "previous", (n, 3)),
                                   (alpha, "alpha", (n, 3)), (distance, "distance", (n,)),
                                   (yaw, "yaw", (n,)), (goal_yaw, "goal_yaw", (n,)),
                                   (measured_xy, "measured_xy", (n, 2)),
                                   (measured_wz, "measured_wz", (n,))):
            self._check(value, name, shape)
        self._check(has_yaw, "has_yaw", (n,), boolean=True)
        if height_ok is not None:
            self._check(height_ok, "height_ok", (n,), boolean=True)
        if stop is None:
            stop = self._zeros(n, True)
        self._check(stop, "stop", (n,), boolean=True)
        valid_alpha = ((alpha >= 0) & (alpha <= 1)).all()
        if self.backend == "numpy":
            if not valid_alpha:
                raise ValueError("alpha must be in [0,1]")
        else:
            self.xp._assert_async(valid_alpha)
        cfg, xp = self.config, self.xp
        active, stopped, aligned, error = self.goal_conditions(
            distance, yaw, goal_yaw, has_yaw, measured_xy, measured_wz, height_ok=height_ok)
        self.terminal_elapsed = xp.where(active & ~stop, self.terminal_elapsed + dt, 0.0)
        self.yaw_turning = active & has_yaw & (
            (self.yaw_turning & (abs(error) > cfg.terminal_yaw_stop_tolerance))
            | (abs(error) > cfg.terminal_yaw_restart_tolerance))
        turn_enabled = self.yaw_turning & (not cfg.position_arrival_only)
        if not cfg.final_yaw_required:
            turn_enabled = turn_enabled & (self.terminal_elapsed <= cfg.terminal_yaw_soft_timeout + 1e-7)
        desired = self._copy(nominal)
        desired[:, :2] = xp.where(active[:, None], 0.0, desired[:, :2])
        turn = self._clip(cfg.terminal_yaw_gain * error,
                          -cfg.terminal_yaw_limit, cfg.terminal_yaw_limit)
        # Brake before turning. Once the measured body settles, track final yaw.
        translation_stopped = ((self._norm(measured_xy) <= cfg.speed_tolerance)
                               & (self._norm(previous[:, :2]) <= 0.05))
        turn = xp.where(translation_stopped & turn_enabled, turn, 0.0)
        desired[:, 2] = xp.where(active, turn, desired[:, 2])
        if projector is not None:
            desired = projector(desired, active)
        result = alpha * previous + (1.0 - alpha) * desired
        result[:, 0] = self._clip(result[:, 0], 0.0, cfg.planar_speed_limit)
        result[:, 1] = self._clip(result[:, 1], -cfg.max_lateral_speed, cfg.max_lateral_speed)
        result[:, 2] = self._clip(result[:, 2], -cfg.max_yaw_rate, cfg.max_yaw_rate)
        length = self._norm(result[:, :2])
        denominator = xp.maximum(length, length * 0 + cfg.planar_speed_limit)
        result[:, :2] = result[:, :2] * (cfg.planar_speed_limit / denominator)[:, None]
        # End the exponential tail rather than retaining tiny forward creep.
        zero_xy = active & (self._norm(result[:, :2]) <= 0.01)
        if projector is not None:
            braking = (desired == 0).all(-1)
            zero_xy = zero_xy | (braking & (self._norm(result[:, :2]) <= 0.01))
        result[:, :2] = xp.where(zero_xy[:, None], 0.0, result[:, :2])
        zero_wz = active & aligned & (abs(result[:, 2]) <= 0.01)
        if projector is not None:
            zero_wz = zero_wz | (braking & (abs(result[:, 2]) <= 0.01))
        result[:, 2] = xp.where(zero_wz, 0.0, result[:, 2])
        command_stopped = ((self._norm(result[:, :2]) <= 0.05)
                           & (abs(result[:, 2]) <= cfg.yaw_rate_tolerance))
        settled = active & stopped & aligned & command_stopped & ~stop
        self.elapsed = xp.where(settled, self.elapsed + dt, 0.0)
        self.ready = (active & ~stop if cfg.position_arrival_only
                      else settled & (self.elapsed + 1e-7 >= cfg.settle_time))
        self.active = active & ~stop
        result = xp.where(stop[:, None] | self.ready[:, None], 0.0, result)
        self.reset(stop)
        self.last_command = self._copy(result)
        return result
