"""DD gait history adapter.

Source model: walk_g1_waq_29/2026-07-15_15-14-55_test_gait/model_34500.pt.
The first post-reset observation fills all frames; order is oldest to newest.
"""
from __future__ import annotations
import math
import torch

DD_GAIT_JOINT_NAMES = (
    "left_hip_pitch_joint", "right_hip_pitch_joint", "waist_yaw_joint",
    "left_hip_roll_joint", "right_hip_roll_joint", "waist_roll_joint",
    "left_hip_yaw_joint", "right_hip_yaw_joint", "waist_pitch_joint",
    "left_knee_joint", "right_knee_joint", "left_shoulder_pitch_joint", "right_shoulder_pitch_joint",
    "left_ankle_pitch_joint", "right_ankle_pitch_joint", "left_shoulder_roll_joint", "right_shoulder_roll_joint",
    "left_ankle_roll_joint", "right_ankle_roll_joint", "left_shoulder_yaw_joint", "right_shoulder_yaw_joint",
    "left_elbow_joint", "right_elbow_joint", "left_wrist_roll_joint", "right_wrist_roll_joint",
    "left_wrist_pitch_joint", "right_wrist_pitch_joint", "left_wrist_yaw_joint", "right_wrist_yaw_joint",
)


class DDGaitObservationHistory:
    frame_dim = 98
    history_length = 10
    joint_dim = 29

    def __init__(self, num_envs: int, device: str | torch.device, step_dt: float = 0.02):
        if not math.isclose(step_dt, 0.02, rel_tol=0, abs_tol=1e-9):
            raise ValueError(f"dd_gait requires 50 Hz control, received step_dt={step_dt}.")
        self.step_dt = step_dt
        self.frames = torch.zeros(num_envs, self.history_length, self.frame_dim, device=device)
        self.initialized = torch.zeros(num_envs, dtype=torch.bool, device=device)
        self.phase_steps = torch.zeros(num_envs, dtype=torch.long, device=device)
        self.gait_start = torch.zeros(num_envs, device=device)
        self.reset()

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        self.frames[ids] = 0
        self.initialized[ids] = False
        self.phase_steps[ids] = 0
        count = self.frames[ids].shape[0]
        self.gait_start[ids] = torch.randint(0, 2, (count,), device=self.frames.device) * 0.5

    def append(self, proprio: torch.Tensor, commands: torch.Tensor):
        if proprio.shape != (self.frames.shape[0], 96) or commands.shape != (self.frames.shape[0], 3):
            raise ValueError("dd_gait requires [num_envs,96] proprioception and [num_envs,3] commands.")
        standing = torch.linalg.vector_norm(commands, dim=1) <= 0.1
        self.phase_steps.masked_fill_(standing, 0)
        phase = ((self.phase_steps * self.step_dt) % 1.0 + self.gait_start) % 1.0
        phase = phase.masked_fill(standing, 0)
        angle = 2.0 * math.pi * phase
        frame = torch.cat((proprio, angle.sin()[:, None], angle.cos()[:, None]), dim=1).clamp(-100.0, 100.0)
        self.frames[:, :-1] = self.frames[:, 1:].clone()
        self.frames[:, -1] = frame
        fresh = ~self.initialized
        self.frames[fresh] = frame[fresh, None, :]
        self.initialized.fill_(True)
        self.phase_steps += 1
        return self.frames.flatten(1)
