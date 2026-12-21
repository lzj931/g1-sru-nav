"""G1 29-DOF rev 1.0 upper body FK. Only measured joint angles and base pose are needed.

Inputs are absolute angles in radians, *not* arm40's offsets from the default pose.
Frames are from the enabled training USD RevoluteJoint localPos0 / localRot0; all
localPos1 are zero and localRot1 identity. Coordinates: metres, x forward, y left,
z up. Each rubber hand collider is attached to the wrist yaw link. A sphere of
radius 0.09 m centred at wrist-local (+0.10,0,0) encloses its mesh (max 0.08493 m).
"""
from functools import lru_cache

import torch


_ARM_PARTS = ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw")
JOINT_NAMES = ("waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint") + tuple(
    f"{side}_{part}_joint" for side in ("left", "right") for part in _ARM_PARTS
)
# g1_29dof_rev_1_0_physics.usd SHA256: cde4ff0378183e4e2063df1fdcad4060df8247eaf1da777f45e2adea0b6dde22
_AXES = "ZXY" + "YXZYXYZ" * 2
_OFFSETS = ((0., 0., 0.), (-.0039635, 0., .044), (0., 0., 0.)) + tuple(
    offset for sign in (1, -1) for offset in (
        (.0039563, .10022 if sign == 1 else -.10021, .24778),
        (0., sign * .038, -.013831), (0., sign * .00624, -.1032), (.015783, 0., -.080518),
        (.1, sign * .00188791, -.01), (.038, 0., 0.), (.046, 0., 0.),
    )
)
# Both shoulder frame offsets matter: omitting these opposing rotations moves the elbow.
_SHOULDER_QUATS = (
    (.99026405811, .13920147717, .000013872204, -.00009868684),
    (.99026823044, -.13917177916, 0., 0.),
    (.99026405811, -.13920147717, .000013872204, .00009868684),
    (.99026823044, .13917177916, 0., 0.),
)


def _rotate(q, v):
    """Apply unit quaternions (scalar first) to column vectors, broadcasting batch axes."""
    xyz = q[..., 1:]
    t = 2. * torch.linalg.cross(xyz, v)
    return v + q[..., :1] * t + torch.linalg.cross(xyz, t)


@lru_cache(maxsize=8)
@torch.inference_mode(False)
def _frames(device, dtype):
    # Cache fixed transforms per device. Form the Rodrigues terms once on the CPU.
    xyz = torch.eye(3, dtype=torch.float64)
    axes = xyz[["XYZ".index(axis) for axis in _AXES]]
    parallel = axes[:, :, None] * axes[:, None, :]
    skew = torch.linalg.cross(axes[:, None], xyz[None]).transpose(-1, -2)
    basis = torch.stack((parallel, xyz - parallel, skew), dim=1)
    quat = torch.tensor(_SHOULDER_QUATS, dtype=torch.float64)
    quat = quat / quat.norm(dim=-1, keepdim=True)
    shoulders = [3, 4, 10, 11]
    basis[shoulders] = _rotate(quat[:, None, None], basis[shoulders].transpose(-1, -2)).transpose(-1, -2)
    return (basis.to(device=device, dtype=dtype), torch.tensor(_OFFSETS, device=device, dtype=dtype))


def arm_fk(joint_angles: torch.Tensor) -> torch.Tensor:
    """[B,17] absolute radians in JOINT_NAMES order → [B,2,4,3] pelvis-relative metres.

    Left then right; nodes are shoulder pitch, elbow, wrist yaw, and hand centre.
    Works on CPU or GPU and preserves input dtype. No Isaac/scene dependency.
    """
    if joint_angles.ndim != 2 or joint_angles.shape[1] != len(JOINT_NAMES) or not joint_angles.is_floating_point():
        raise ValueError("G1 FK requires a floating [B,17] tensor of absolute joint angles in radians")
    batch = joint_angles.shape[0]
    basis, offsets = _frames(joint_angles.device, joint_angles.dtype)
    angles = joint_angles[..., None, None]
    rotation = basis[:, 0] + angles.cos() * basis[:, 1] + angles.sin() * basis[:, 2]
    # Each column-vector transform is T(parent, joint0) @ R(axis, angle).
    # Compute the two arms together, with shared pelvis → torso kinematics.
    waist = rotation[:, 0] @ rotation[:, 1] @ rotation[:, 2]
    waist_position = rotation[:, 0] @ offsets[1]
    arm_rot = rotation[:, 3:].reshape(batch, 2, 7, 3, 3)
    arm_offset = offsets[3:].reshape(2, 7, 3, 1)
    position = waist_position[:, None, :, None]
    orientation = waist[:, None]
    nodes = []
    for i in range(7):
        position = position + orientation @ arm_offset[:, i]
        orientation = orientation @ arm_rot[:, :, i]
        if i in (0, 3, 6):
            nodes.append(position.squeeze(-1))
    nodes.append(position.squeeze(-1) + .10 * orientation[..., 0])
    return torch.stack(nodes, dim=2)


@lru_cache(maxsize=16)
@torch.inference_mode(False)
def _indices(names, device):
    bad = [name for name in JOINT_NAMES if names.count(name) != 1]
    if bad:
        raise ValueError("G1 FK missing or duplicate joints: " + ", ".join(bad))
    return torch.tensor([names.index(name) for name in JOINT_NAMES], device=device, dtype=torch.long)


def arm_nodes_from_joints(robot) -> torch.Tensor:
    """Read robot.data without modifying it; return [B,2,4,3] world coordinates."""
    data = robot.data
    angles = data.joint_pos
    indices = _indices(tuple(robot.joint_names), angles.device)
    local = arm_fk(angles.index_select(1, indices))
    q = data.root_link_quat_w
    q = q / q.norm(dim=-1, keepdim=True)
    return _rotate(q[:, None, None], local) + data.root_link_pos_w[:, None, None]
