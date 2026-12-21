"""CPU tests against G1 USD reference poses; no Isaac, scene, or GPU required."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch


path = Path(__file__).resolve().parents[1] / 'isaaclab_nav_task/navigation/mdp/navigation/g1_upper_fk.py'
spec = importlib.util.spec_from_file_location('g1_upper_fk', path)
fk = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fk)


def test_neutral_pose_matches_authored_usd_transforms():
    # UsdGeom.XformCache on G1 rev 1.0 rigid links, relative to pelvis.
    expected = torch.tensor([
        [[-.0000072, .10022, .29178], [.0157745, .1468084, .1052428],
         [.1997743, .1486617, .0952328], [.2997743, .1486617, .0952328]],
        [[-.0000072, -.10021, .29178], [.0157745, -.1467984, .1052428],
         [.1997743, -.1486517, .0952328], [.2997743, -.1486517, .0952328]],
    ])
    with torch.inference_mode():
        actual = fk.arm_fk(torch.zeros(1, 17))
    # Authored default link transforms have a small rounding/axis discrepancy (<0.02 mm).
    torch.testing.assert_close(actual[0], expected, atol=2.5e-5, rtol=0)


def test_full_chain_against_independent_usd_joint_frame_composition():
    # Reference computed by composing 4x4 matrices from USD localPos/Rot/Axis with SciPy Rotation.
    angles = torch.tensor([[.31, -.22, .16, .24, .34, -.42, .82, .12, -.32, -.56,
                            .16, -.28, .25, .78, -.18, .19, .47]], dtype=torch.float64)
    expected = torch.tensor([
        [[-.0085396429, .1558740358, .2602332299], [-.0847692929, .1966273146, .0757627551],
         [-.0218294983, .1782004943, -.0937076880], [.0150188655, .1125893839, -.1595664784]],
        [[.0511295614, -.0304015833, .3039729945], [.0479930356, -.1668793642, .1547724787],
         [.1258239681, -.2008697990, -.0086132673], [.1290554490, -.1949520441, -.1083856969]],
    ], dtype=torch.float64)
    torch.testing.assert_close(fk.arm_fk(angles)[0], expected, atol=1e-7, rtol=0.)


def test_wrist_rotation_moves_only_hand_and_waist_rotation_moves_both_arms():
    q = torch.zeros(3, 17)
    q[1, fk.JOINT_NAMES.index('left_wrist_yaw_joint')] = torch.pi / 2
    q[2, fk.JOINT_NAMES.index('waist_yaw_joint')] = torch.pi / 2
    nodes = fk.arm_fk(q)
    assert nodes.shape == (3, 2, 4, 3)
    torch.testing.assert_close(nodes[0, 0, :3], nodes[1, 0, :3])
    torch.testing.assert_close(nodes[0, 1], nodes[1, 1])
    assert (nodes[0, 0, 3] - nodes[1, 0, 3]).norm().item() == pytest.approx(.1 * 2**.5)
    x, y, z = nodes[0].unbind(-1)
    torch.testing.assert_close(nodes[2], torch.stack((-y, x, z), -1))


def test_world_transform_named_absolute_angles_and_missing_joint():
    q = torch.linspace(-.7, .5, 34).reshape(2, 17)
    names = ('left_knee_joint', *reversed(fk.JOINT_NAMES))
    data = SimpleNamespace(joint_pos=torch.cat((torch.ones(2, 1), q.flip(-1)), -1),
                           root_link_pos_w=torch.tensor([[2., 4., .8], [-3., 9., .7]]),
                           root_link_quat_w=torch.tensor([[.5**.5, .5**.5, 0., 0.], [0., 0., 1., 0.]]))
    robot = SimpleNamespace(joint_names=names, data=data)
    x, y, z = fk.arm_fk(q).unbind(-1)
    expected = torch.stack((torch.stack((x[0], -z[0], y[0]), -1), torch.stack((-x[1], y[1], -z[1]), -1)))
    torch.testing.assert_close(fk.arm_nodes_from_joints(robot), expected + data.root_link_pos_w[:, None, None])
    robot.joint_names = names[:-1]
    with pytest.raises(ValueError, match='waist_yaw_joint'):
        fk.arm_nodes_from_joints(robot)
    with pytest.raises(ValueError, match='17'):
        fk.arm_fk(q[:, 3:])
