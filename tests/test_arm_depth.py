"""CPU checks for the optional metric arm-obstacle adapter, no Isaac Lab import."""
import importlib.util
import math
from pathlib import Path
import sys
from types import SimpleNamespace as NS

import pytest
import torch


MODULE = Path(__file__).resolve().parents[1] / 'isaaclab_nav_task/navigation/mdp/navigation/arm_depth.py'
SPEC = importlib.util.spec_from_file_location('depth_test.arm_depth', MODULE)
depth = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(depth)


@pytest.fixture
def env(monkeypatch):
    batch = 2
    identity = torch.tensor([[1., 0., 0., 0.]]).repeat(batch, 1)
    positions = torch.zeros(batch, 3)
    robot = NS(data=NS(root_link_pos_w=positions.clone(), root_link_quat_w=identity.clone(),
                       body_link_pos_w=torch.full((batch, 10, 3), 9.)),
               body_names=[f'{side}_{part}_link' for side in ('left', 'right')
                           for part in ('hip_pitch', 'hip_roll', 'hip_yaw', 'knee', 'ankle_roll')],
               arms=torch.full((batch, 2, 4, 3), 8.))
    monkeypatch.setitem(sys.modules, 'depth_test.g1_upper_fk', NS(arm_nodes_from_joints=lambda robot: robot.arms))
    scene = {'robot': robot}
    states = {}
    for name, shape in [(depth.HEAD, (40, 64)), (depth.WAIST, (48, 36))]:
        rays = torch.tensor([1., 0., 0.]).repeat(batch, shape[0] * shape[1], 1)
        scene[name] = NS(data=NS(pos_w=positions.clone(), quat_w_world=identity.clone()),
                         image_shape=shape, ray_directions=rays,
                         _timestamp=torch.zeros(batch), _timestamp_last_update=torch.zeros(batch))
        states[name] = NS(time_lags=torch.zeros(batch, dtype=torch.long), max_delay=2,
                          buffer=NS(_circular_buffer=NS(current_length=torch.ones(batch, dtype=torch.long))))
    return NS(scene=scene, common_step_counter=0, step_dt=.2, states=states,
              delay_manager=NS(enabled=True, get_or_create_depth_delay_buffer=states.__getitem__))


def push(env, name, value):
    z = torch.full((2, *env.scene[name].image_shape, 1), float(value))
    depth.record_arm_depth(env, name, z)


def tick(env, step, head, waist):
    env.common_step_counter = step
    for name, value in [(depth.HEAD, head), (depth.WAIST, waist)]:
        env.states[name].buffer._circular_buffer.current_length.fill_(min(step + 1, 3))
        push(env, name, value)
    return depth.get_arm_obstacles(env)


def test_pinhole_axial_depth_and_full_root_rotation(env):
    sensor = env.scene[depth.HEAD]
    sensor.data.pos_w[:, 2] = .2
    sensor.ray_directions[:] = torch.tensor([.8, .6, 0.])
    points, valid = tick(env, 0, .8, 1.)
    assert valid.all() and points.shape == (2, 384, 3)
    torch.testing.assert_close(points[0, 0], torch.tensor([.8, .6, .2]))
    # A roll rotates y/z; yaw-only compensation would fail here.
    env.scene['robot'].data.root_link_quat_w[0] = torch.tensor([.5**.5, .5**.5, 0., 0.])
    points, _ = depth.get_arm_obstacles(env)
    torch.testing.assert_close(points[0, 0], torch.tensor([.8, .2, -.6]))


@pytest.mark.parametrize('name', [depth.HEAD, depth.WAIST])
def test_guard_keeps_lateral_return_at_offset_hand_without_adding_points(env, name):
    # The nearer axial return is closer to the wrist, but the lateral one
    # leaves only 2 cm to the offset hand. The second robot has no hand nearby.
    env.scene['robot'].arms[0, 1] = torch.tensor([
        [.60, .25, .45], [.60, .25, .20], [.60, .25, 0.], [.60, .35, 0.]])
    sensor = env.scene[name]
    h, w = sensor.image_shape
    xyz = torch.tensor([.50, .10, 0.]).repeat(2, h, w, 1)
    xyz[:, :, 4:9] = torch.tensor([.60, .46, 0.])
    sensor.ray_directions = torch.nn.functional.normalize(xyz.flatten(1, 2), dim=-1)
    env.cfg = NS(arm_guard_enabled=False)
    depth.record_arm_depth(env, name, xyz[..., 0])
    history = env._arm_depth_history[name]
    original, valid = history.read(0, env.step_dt)
    assert valid.all()
    torch.testing.assert_close(original[:, 0], xyz[:, 0, 0])
    env.cfg.arm_guard_enabled = True
    env.common_step_counter = 1
    depth.record_arm_depth(env, name, xyz[..., 0])
    guarded, valid = history.read(1, env.step_dt)
    assert valid.all() and guarded.shape == original.shape
    torch.testing.assert_close(guarded[0, 0], xyz[0, 0, 5])
    torch.testing.assert_close(guarded[1, 0], original[1, 0])


def test_delays_do_not_expose_future_frames_and_allow_partial_reset(env):
    env.states[depth.HEAD].time_lags[:] = torch.tensor([2, 0])
    env.states[depth.WAIST].time_lags[:] = torch.tensor([0, 1])
    for step in range(8):
        cloud, valid = tick(env, step, .5 + .1 * step, 1. + .1 * step)
        assert valid.all()
        expected = torch.tensor([[.5 + .1 * max(0, step - 2), 1. + .1 * step],
                                 [.5 + .1 * step, 1. + .1 * max(0, step - 1)]])
        torch.testing.assert_close(cloud[:, [0, 256], 0], expected)
        # Recent history cannot leak frames which have yet to reach this camera's delay.
        assert not (cloud[0, :256, 0].sub(expected[0, 0]).gt(1e-5) & (cloud[0, :256, 0] < 10)).any()
    depth.reset_arm_obstacles(env, torch.tensor([0]))
    cloud, valid = depth.get_arm_obstacles(env)
    assert valid.tolist() == [False, True] and (cloud[0] > 100).all()
    for state in env.states.values():
        state.buffer._circular_buffer.current_length[0] = 1
    push(env, depth.HEAD, .35)
    push(env, depth.WAIST, .65)
    cloud, valid = depth.get_arm_obstacles(env)
    assert valid.all() and (cloud[0, 64:256] > 100).all() and (cloud[0, 288:] > 100).all()


def test_capture_pose_and_short_lateral_memory(env):
    env.delay_manager.enabled = False
    # Rotate the camera and then move: a former forward obstacle is now lateral.
    env.scene[depth.HEAD].data.quat_w_world[0] = torch.tensor([.5**.5, 0., 0., .5**.5])
    tick(env, 0, .8, 1.)
    env.scene[depth.HEAD].data.quat_w_world[0] = torch.tensor([1., 0., 0., 0.])
    env.scene[depth.HEAD].data.pos_w[0, 0] = .35
    env.scene['robot'].data.root_link_pos_w[0, 0] = .35
    cloud, _ = tick(env, 1, 1., 1.)
    torch.testing.assert_close(cloud[0, 0], torch.tensor([1., 0., 0.]))
    torch.testing.assert_close(cloud[0, 64], torch.tensor([-.35, .8, 0.]))
    for step in range(2, 5):
        cloud, _ = tick(env, step, 1., 1.)
    assert (cloud[0, :256, 1] == 0).all()


def test_nonfinite_invalid_missing_or_stale_camera_never_reports_valid(env):
    cloud, valid = depth.get_arm_obstacles(env)
    assert not valid.any() and (cloud > 100).all()
    for step, value in enumerate([float('nan'), 0., float('inf'), .19, 2.]):
        cloud, valid = tick(env, step, 1., value)
        assert not valid.any() and torch.isfinite(cloud).all()
    env.scene[depth.WAIST]._timestamp[0] = .3
    cloud, valid = tick(env, 5, 1., .85)
    assert valid.tolist() == [False, True]
    env.common_step_counter += 1
    assert not depth.get_arm_obstacles(env)[1].any()


def test_capsule_self_filter_keeps_neighbor_and_rejects_floor(env):
    env.scene['robot'].arms[0, 0, :, 0] = .6
    env.scene['robot'].arms[0, 0, :, 1] = torch.tensor([-.1, .1, .2, .3])
    env.scene['robot'].arms[0, 0, :, 2] = 0.
    env.scene[depth.HEAD].ray_directions[:] = torch.tensor([.8, 0., -.6])
    cloud, valid = tick(env, 0, 1., .6)
    assert valid.tolist() == [False, True]
    assert (cloud[:, :256] > 100).all()
    assert (cloud[0, 256:] > 100).all() and (cloud[1, 256:288, 0] == .6).all()
    cloud, _ = tick(env, 1, 1., .68)
    assert (cloud[0, 256:288, 0] == .68).all()


def _load(monkeypatch, name):
    spec = importlib.util.spec_from_file_location(f'depth_test.{name}', MODULE.with_name(f'{name}.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setitem(sys.modules, spec.name, module)
    return module


def test_g1_fk_mask_with_actual_joint_order_and_external_reset(env, monkeypatch):
    fk = _load(monkeypatch, 'g1_upper_fk')
    robot = env.scene['robot']
    robot.joint_names = list(reversed(fk.JOINT_NAMES))
    robot.data.joint_pos = torch.zeros(2, len(robot.joint_names))
    hands = fk.arm_nodes_from_joints(robot)[:, :, -1]
    assert depth._waist_self_mask(hands, robot).all()
    # Farthest rubber-hand mesh vertices in each zero-angle wrist frame.
    wrist = fk.arm_nodes_from_joints(robot)[:, :, 2]
    tips = wrist + torch.tensor([[.172873, -.041903, .006883], [.172873, .041903, .006883]])
    assert depth._waist_self_mask(tips, robot).all()
    assert not depth._waist_self_mask(hands + torch.tensor([.12, 0., 0.]), robot).any()
    with torch.inference_mode():
        cloud, valid = tick(env, 250000, 1., .8)
        assert valid.all()
    depth.reset_arm_obstacles(env)
    assert not depth.get_arm_obstacles(env)[1].any()


def test_waist_rejects_offset_hip_returns_but_keeps_nearby_obstacle(env):
    robot = env.scene['robot']
    robot.data.body_link_pos_w[:, :5] = torch.tensor([
        [0., .10, 0.], [0., .14, -.06], [0., .14, -.16],
        [0., .10, -.34], [0., .10, -.66]])
    # Both points are outside the old straight hip-pitch to knee envelope.
    points = torch.tensor([[[0., .21, -.13], [0., .24, -.13]]]).repeat(2, 1, 1)
    assert depth._waist_self_mask(points, robot).tolist() == [[True, False]] * 2


def test_invalid_pose_or_self_mask_never_enters_delayed_memory(env):
    env.scene['robot'].arms[0, 0, 0] = torch.nan
    env.scene['robot'].data.root_link_quat_w[1] = 0.
    _, valid = tick(env, 0, 1., 1.)
    assert not valid.any()
    env.scene['robot'].arms.fill_(8.)
    env.scene['robot'].data.root_link_quat_w[1, 0] = 1.
    env.states[depth.WAIST].time_lags[:] = 1
    _, valid = tick(env, 1, 1., 1.)
    assert not valid.any()
    _, valid = tick(env, 2, 1., 1.)
    assert valid.all()


def test_pitched_cameras_and_action_sweep_in_empty_room_and_at_wall(env, monkeypatch):
    """Intersect nominal camera rays with a floor and a full-height wall, no scene APIs."""
    fk = _load(monkeypatch, 'g1_upper_fk')
    monkeypatch.setitem(sys.modules, 'depth_test.arm_depth', depth)
    sweep = _load(monkeypatch, 'arm_sweep')
    env.device = 'cpu'
    env.command_manager = NS(get_term=lambda _: NS(replan_blocked=lambda requested: requested.clone()))
    robot = env.scene['robot']
    robot.joint_names = fk.JOINT_NAMES
    robot.data.joint_pos = torch.tensor([[0., 0., 0., .35, .18, 0., .87, 0., 0., 0.,
                                         .35, -.18, 0., .87, 0., 0., 0.]]).repeat(2, 1)
    robot.data.joint_vel = torch.zeros_like(robot.data.joint_pos)
    robot.data.root_lin_vel_b = robot.data.root_ang_vel_b = torch.zeros(2, 3)
    robot.data.root_link_pos_w[:, 2] = .8
    limits = NS(planar_speed_limit=.8, max_lateral_speed=.5, max_yaw_rate=1.57)
    go = torch.tensor([[.8, 0., 0.]]).repeat(2, 1)

    def project():
        return sweep.project_velocity(env, go, torch.zeros_like(go), torch.full_like(go, .5),
                                      limits, torch.zeros(2, dtype=torch.bool))

    assert (project() == 0).all()  # No observations yet.
    for name, hfov, vfov, pitch, x, z in [(depth.HEAD, 87, 58, 47.6, .05762, .42987),
                                         (depth.WAIST, 45.2, 58.06, 70., .1136, .0473)]:
        sensor = env.scene[name]
        h, w = sensor.image_shape
        r, c = torch.meshgrid(torch.arange(h), torch.arange(w), indexing='ij')
        left = (1 - 2 * (c + .5) / w) * math.tan(math.radians(hfov / 2))
        up = (1 - 2 * (r + .5) / h) * math.tan(math.radians(vfov / 2))
        rays = torch.stack((torch.ones_like(left), left, up), -1).flatten(0, 1)
        sensor.ray_directions[:] = rays / rays.norm(dim=-1, keepdim=True)
        sensor.data.pos_w[:] = torch.tensor([x - .00396, .01753, .844 + z])
        a = math.radians(pitch)
        sensor.data.quat_w_world[:] = torch.tensor([math.cos(a / 2), 0., math.sin(a / 2), 0.])
        # Analytic optical-axis depths, independent of the adapter's quaternion rotation.
        floor = (.844 + z) / (math.sin(a) - up * math.cos(a))
        wall = (.2 - x + .00396) / (math.cos(a) + up * math.sin(a))
        hit = torch.where(wall > 0, torch.minimum(wall, floor), floor)
        depth.record_arm_depth(env, name, torch.stack((floor, hit)))
    command = project()
    assert env._arm_sweep_decision['valid'].all()
    torch.testing.assert_close(command[0], go[0])
    torch.testing.assert_close(command[1], torch.zeros(3))
    assert env._arm_sweep_decision['replan_requested'].tolist() == [False, True]
    env.common_step_counter += 1
    assert (project() == 0).all()  # No sensor updates this tick.
    assert not env._arm_sweep_decision['replan_requested'].any()
