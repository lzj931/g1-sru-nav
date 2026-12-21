"""Navigation-only G1 arm proprioception; no low-level actions or scene truth.

Layout: [14 joint offsets (rad), 14 joint velocities / 10 (rad/s),
         left elbow, left wrist, right elbow, right wrist positions (metres)].
Positions use rigid-link origins in the root-link frame, not COM positions.
An articulation's link poses are its forward-kinematics output. Deployment must
compute the same poses from the matching model and measured joints, including
waist joints; no obstacle labels or world positions are actor inputs.
"""
from __future__ import annotations
import torch

ARM_JOINT_NAMES = tuple(f"{side}_{part}_joint" for side in ("left", "right") for part in
    ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw"))
ARM_LINK_NAMES = ("left_elbow_link", "left_wrist_yaw_link", "right_elbow_link", "right_wrist_yaw_link")
ARM_STATE_DIM = 40
JOINT_POSITION_SCALE_RAD = 1.0
JOINT_VELOCITY_SCALE_RAD_S = 10.0
LINK_POSITION_SCALE_M = 1.0


def arm_state_from_measurements(joint_offsets, joint_velocities, link_positions_w, root_position_w, root_quaternion_w):
    """Convert aligned measurements to the 40-D, world-transform-invariant contract.

    q is scalar-first (wxyz); all tensors share their leading batch dimensions.
    The caller supplies already ordered joints and links. Do not infer order
    from substring matches or use world coordinates directly in the network.
    """
    if joint_offsets.shape[-1] != 14 or joint_velocities.shape != joint_offsets.shape:
        raise ValueError("Arm observations require fourteen ordered joint angles and velocities.")
    if link_positions_w.shape != (*joint_offsets.shape[:-1], 4, 3):
        raise ValueError("Arm observations require four ordered rigid-link origins.")
    if root_position_w.shape != (*joint_offsets.shape[:-1], 3) or root_quaternion_w.shape != (*joint_offsets.shape[:-1], 4):
        raise ValueError("Invalid root-link pose shape for arm observations.")
    norm = root_quaternion_w.norm(dim=-1, keepdim=True)
    if not torch.isfinite(norm).all() or (norm < 1e-6).any():
        raise ValueError("Invalid root-link quaternion in arm observations.")
    q = root_quaternion_w / norm
    vector = link_positions_w - root_position_w.unsqueeze(-2)
    # Quaternion inverse rotation: R(q)^T * (p_link_world - p_root_world).
    xyz = -q[..., 1:].unsqueeze(-2).expand_as(vector)
    cross = 2.0 * torch.cross(xyz, vector, dim=-1)
    local = vector + q[..., :1].unsqueeze(-2) * cross + torch.cross(xyz, cross, dim=-1)
    output = torch.cat((joint_offsets / JOINT_POSITION_SCALE_RAD,
                        joint_velocities / JOINT_VELOCITY_SCALE_RAD_S,
                        local.flatten(-2) / LINK_POSITION_SCALE_M), dim=-1)
    if not torch.isfinite(output).all():
        raise ValueError("Non-finite arm proprioception; refusing a fabricated replacement.")
    return output


@torch.no_grad()
def navigation_arm_state(env):
    """Read-only observation: never writes joint state, actions or controller buffers."""
    robot = env.scene["robot"]
    cached = getattr(env, "_navigation_arm_state_indices", None)
    signature = (id(robot), tuple(robot.joint_names), tuple(robot.body_names))
    if cached is None or cached[0] != signature:
        missing = [name for name in ARM_JOINT_NAMES if name not in robot.joint_names]
        missing += [name for name in ARM_LINK_NAMES if name not in robot.body_names]
        if missing:
            raise ValueError("G1 arm observation joints/links are missing: " + ", ".join(missing))
        joints = [robot.joint_names.index(name) for name in ARM_JOINT_NAMES]
        links = [robot.body_names.index(name) for name in ARM_LINK_NAMES]
        cached = (signature, joints, links)
        env._navigation_arm_state_indices = cached
    _, joints, links = cached
    data = robot.data
    return arm_state_from_measurements(data.joint_pos[:, joints] - data.default_joint_pos[:, joints],
        data.joint_vel[:, joints], data.body_link_pos_w[:, links], data.root_link_pos_w, data.root_link_quat_w)


def arm_observation_contract():
    return dict(enabled=True, version=1, dimension=40, embedding_dimension=64,
        joint_names=list(ARM_JOINT_NAMES), link_names=list(ARM_LINK_NAMES),
        frame="root rigid-link actor frame; x forward, y left, z up; quaternion wxyz",
        layout=["joint_position_minus_default[14]", "joint_velocity[14]", "link_position_in_root[4,3]"],
        joint_position_scale_rad=JOINT_POSITION_SCALE_RAD,
        joint_velocity_scale_rad_s=JOINT_VELOCITY_SCALE_RAD_S, link_position_scale_m=LINK_POSITION_SCALE_M,
        actor_slice=[13,53], critic_slice=[32,72], actor_dimension=5173, critic_dimension=8329,
        observation_order="existing state, arm40, existing time/height if critic, head2560, waist2560",
        network="separate actor/critic MLP40-64-64; arm embedding joins attention query and SRU input",
        deployment="matching joint order/defaults and FK of full base-to-arm chain required",
        low_level_controller_changed=False)
