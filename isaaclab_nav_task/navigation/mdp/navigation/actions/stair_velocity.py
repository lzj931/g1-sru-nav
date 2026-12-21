"""Candidate SI-command governor; use identical explicit stair masks in train/deploy.

The navigation observation remains unchanged. Instantiate after converting the
policy action to (vx [m/s], vy [m/s], wz [rad/s]). PyTorch is imported only for
the torch backend. This module has not been validated on the laboratory scene.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from numbers import Real

import numpy as np


@dataclass(frozen=True)
class StairVelocityConfig:
    enabled: bool = False
    target_vx: float = 0.5
    max_accel_vx: float = 0.5
    exit_confirm_steps: int = 2
    max_abs_vy: float | None = None
    max_abs_wz: float | None = None

    def __post_init__(self):
        if not isinstance(self.enabled, bool):
            raise ValueError("enabled must be bool")
        for name in ("target_vx", "max_accel_vx", "max_abs_vy", "max_abs_wz"):
            value = getattr(self, name)
            if value is None and name.startswith("max_abs_"):
                continue
            if (isinstance(value, bool) or not isinstance(value, Real)
                    or not math.isfinite(value)
                    or value < 0 or (name in ("target_vx", "max_accel_vx") and value == 0)):
                raise ValueError(f"{name} must be finite and "
                                 + ("positive" if name in ("target_vx", "max_accel_vx")
                                    else "nonnegative or None"))
        if (isinstance(self.exit_confirm_steps, bool)
                or not isinstance(self.exit_confirm_steps, int)
                or self.exit_confirm_steps < 1):
            raise ValueError("exit_confirm_steps must be a positive integer")


class StairVelocityGovernor:
    """Batched command governor with no environment loops or GPU scalar reads.

    Enabled operation requires explicit boolean (N,) masks: approach is the
    preparation zone, on_stairs the actual stair occupancy, and exit_clear means
    the whole robot has cleared the stairs. The coarse legacy on_stairs region
    must not be substituted for these masks. dt is a finite Python/NumPy scalar
    in seconds. stop overrides every mode, immediately outputs zero, and resets
    that environment. active includes the smooth exit-to-policy transition.
    """

    def __init__(self, num_envs, config=None, backend="numpy", device=None):
        if isinstance(num_envs, bool) or not isinstance(num_envs, int) or num_envs < 1:
            raise ValueError("num_envs must be a positive integer")
        self.num_envs = num_envs
        self.config = config if config is not None else StairVelocityConfig()
        if not isinstance(self.config, StairVelocityConfig):
            raise TypeError("config must be StairVelocityConfig")
        self.config.__post_init__()
        self.backend = backend
        if backend == "numpy":
            self.xp = np
            self.device = None
            self._zeros = lambda shape, dtype: np.zeros(shape, dtype=dtype)
            self._bool, self._int = np.bool_, np.int64
        elif backend == "torch":
            import torch
            self.xp = torch
            self.device = torch.device(device or "cpu")
            self._zeros = lambda shape, dtype: torch.zeros(shape, dtype=dtype, device=self.device)
            self._bool, self._int = torch.bool, torch.int64
        else:
            raise ValueError("backend must be 'numpy' or 'torch'")
        self._holding = self._zeros(num_envs, self._bool)
        self._releasing = self._zeros(num_envs, self._bool)
        self._traversing = self._zeros(num_envs, self._bool)
        self._entry_unprepared = self._zeros(num_envs, self._bool)
        self._clear_count = self._zeros(num_envs, self._int)
        dtype = np.float32 if backend == "numpy" else self.xp.float32
        self._last_command = self._zeros((num_envs, 3), dtype)

    def _copy(self, value):
        return value.copy() if self.backend == "numpy" else value.clone()

    def _check_array(self, value, name, shape, boolean=False):
        xp = self.xp
        array_type = np.ndarray if self.backend == "numpy" else xp.Tensor
        if not isinstance(value, array_type) or tuple(value.shape) != shape:
            raise ValueError(f"{name} must be a {self.backend} array of shape {shape}")
        if self.backend == "torch" and value.device != self._holding.device:
            raise ValueError(f"{name} must be on device {self._holding.device}")
        if boolean:
            if value.dtype != self._bool:
                raise ValueError(f"{name} must have boolean dtype")
        else:
            floating = (np.issubdtype(value.dtype, np.floating)
                        if self.backend == "numpy" else value.is_floating_point())
            if not floating:
                raise ValueError(f"{name} must have floating dtype")
            finite = xp.isfinite(value).all()
            if self.backend == "numpy":
                if not finite:
                    raise ValueError(f"{name} must contain only finite values")
            else:
                # Device-side assertion: do not call bool(), item(), or cpu().
                # One-argument form also supports the deployment Torch 1.13.
                xp._assert_async(finite)

    def _mask(self, value, name, required=False):
        if value is None:
            if required:
                raise ValueError(f"enabled stair governor requires explicit {name} mask")
            return self._zeros(self.num_envs, self._bool)
        self._check_array(value, name, (self.num_envs,), boolean=True)
        return value

    @property
    def active(self):
        return self._holding | self._releasing

    @property
    def traversing(self):
        return self._copy(self._traversing)

    @property
    def entry_unprepared(self):
        """One-update pulse on first stair entry with unprepared previous vx."""
        return self._copy(self._entry_unprepared)

    @property
    def last_command(self):
        return self._copy(self._last_command)

    def reset(self, env_ids=None):
        """Clear all state, or selected indices (including an (N,) bool mask)."""
        ids = slice(None) if env_ids is None else env_ids
        for state in (self._holding, self._releasing, self._traversing,
                      self._entry_unprepared, self._clear_count, self._last_command):
            state[ids] = 0

    def update(self, commands, *, approach=None, on_stairs=None, exit_clear=None,
               stop=None, dt):
        self._check_array(commands, "commands", (self.num_envs, 3))
        if (isinstance(dt, bool) or not isinstance(dt, Real)
                or not math.isfinite(dt) or dt < 0):
            raise ValueError("dt must be a finite, nonnegative scalar in seconds")
        cfg, xp = self.config, self.xp
        approach = self._mask(approach, "approach", cfg.enabled)
        stairs = self._mask(on_stairs, "on_stairs", cfg.enabled)
        clear = self._mask(exit_clear, "exit_clear", cfg.enabled)
        stopped = self._mask(stop, "stop")
        result = self._copy(commands)

        if cfg.enabled:
            running = ~stopped
            entering = stairs & ~self._traversing & running
            self._entry_unprepared = entering & (abs(self._last_command[:, 0] - cfg.target_vx) > 1e-4)
            self._traversing = (self._traversing | stairs) & running
            self._holding = (self._holding | approach | stairs) & running
            self._clear_count = xp.where(
                self._traversing & clear & ~stairs, self._clear_count + 1, 0)
            exited = self._traversing & (self._clear_count >= cfg.exit_confirm_steps)
            cancelled = self._holding & ~self._traversing & ~approach & ~stairs
            # Clearing one flight may coincide with the next flight's approach.
            # Keep the target in that case instead of producing a release pulse.
            self._holding = self._holding & ~cancelled & (~exited | approach | stairs)
            self._traversing = self._traversing & ~exited
            self._releasing = ((self._releasing | exited | cancelled)
                               & ~self._holding & running)

            target = xp.where(self._holding, cfg.target_vx, commands[:, 0])
            limit = cfg.max_accel_vx * dt
            delta = target - self._last_command[:, 0]
            change = (np.clip(delta, -limit, limit) if self.backend == "numpy"
                      else xp.clamp(delta, -limit, limit))
            slew_vx = self._last_command[:, 0] + change
            # Assign the exact target once reachable, avoiding rounding drift.
            slew_vx = xp.where(abs(delta) <= limit, target, slew_vx)
            active = self.active
            result[:, 0] = xp.where(active, slew_vx, commands[:, 0])
            for axis, bound in ((1, cfg.max_abs_vy), (2, cfg.max_abs_wz)):
                if bound is not None:
                    clipped = (np.clip(commands[:, axis], -bound, bound)
                               if self.backend == "numpy"
                               else xp.clamp(commands[:, axis], -bound, bound))
                    result[:, axis] = xp.where(active, clipped, commands[:, axis])
            self._releasing = self._releasing & (abs(delta) > limit)
        else:
            self.reset()

        result[stopped] = 0
        self.reset(stopped)
        self._last_command = (self._copy(result) if self.backend == "numpy"
                              else result.detach().clone())
        return result
