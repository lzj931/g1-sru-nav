"""Exercise the real simple7 SI controller against the candidate predictor, CPU only."""
import importlib
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace as NS

import torch

pkg = ModuleType('sweep_checks')
pkg.__path__ = [str(Path(__file__).resolve().parents[1] / 'isaaclab_nav_task/navigation/mdp/navigation')]
sys.modules[pkg.__name__] = pkg
sweep = importlib.import_module('sweep_checks.arm_sweep')
contract = importlib.import_module('sweep_checks.navigation_contract')
limits = contract.NavigationContractConfig()


def test_first_execution_reproduces_each_candidate_with_independent_axis_delays():
    torch.manual_seed(17)
    n = 52
    nominal = 2 * torch.randn(n, 3)
    previous = .42 * torch.randn_like(nominal)
    alpha = torch.rand_like(nominal)
    previous[0] = .013
    alpha[0] = .5
    targets, first, _ = sweep.velocity_rollout(nominal, previous, alpha, previous, limits, .2)
    controller = contract.NavigationContract(n, backend='torch')
    for k in range(6):
        out = controller.update(nominal, previous, alpha, distance=torch.full((n,), 10.),
                                yaw=torch.zeros(n), goal_yaw=torch.zeros(n), has_yaw=torch.zeros(n, dtype=torch.bool),
                                measured_xy=previous[:, :2], measured_wz=previous[:, 2], dt=.2,
                                projector=lambda desired, active: targets[:, k])
        torch.testing.assert_close(out, first[:, k])
        assert torch.all(out[:, :2].norm(dim=-1) <= .800001)
    torch.testing.assert_close(first[0, 3], torch.zeros(3))


def test_braking_predicts_forward_motion_and_preserves_learned_lateral_motion():
    v = torch.tensor([[.8, 0., 0.]])
    cmd = torch.tensor([[.5, -.32, .2]])
    targets, first, poses = sweep.velocity_rollout(cmd, v, torch.full_like(v, .5), v, limits, .2)
    torch.testing.assert_close(first[0, 3], torch.tensor([.4, 0., 0.]))
    torch.testing.assert_close(poses[0, 3, -1], torch.tensor([.225, 0., 0.]))
    torch.testing.assert_close(targets[0, 0], cmd[0])
    assert (first[0, [0, 1, 2, 4, 5], 1] < 0).all()
    assert first[0, 4, 2] > 0 > first[0, 5, 2]


def test_single_direction_wins_ties_and_invalid_camera_brakes():
    margins = torch.tensor([[-.01, .01, .02, .12, .11, .11]]).repeat(5, 1)
    margins[0, 4] = -.1
    margins[1, 5] = -.1
    valid = torch.tensor([True, True, True, True, False])
    idx, blocked = sweep.choose_action(margins, margins, valid, torch.zeros(5, 3), torch.tensor([4, 5, 4, 5, 0]))
    assert idx.tolist() == [5, 4, 4, 5, 3]
    assert blocked.tolist() == [False, False, False, False, True]


def test_swing_toward_obstacle_between_safe_endpoints_including_hand_tip():
    nodes = sweep.arm_fk(torch.zeros(1, 17)).unsqueeze(1).repeat(1, 9, 1, 1, 1)
    point = nodes[:, 0, 0, 2] + torch.tensor([.17, 0., 0.])
    # Point beyond the old 13cm wrist sphere. Reach it midway, then move back.
    nodes[:, :, 0, 3, 0] -= .12
    nodes[:, 4, 0, 3, 0] += .12
    path = torch.zeros(1, 1, 8, 3)
    swept, end, now = sweep.sweep_clearance(path, point[:, None], nodes)
    assert now.item() > 0 and end.item() > 0 and swept.item() < 0


def test_partial_episode_reset_keeps_the_last_terminal_decision(monkeypatch):
    depth = importlib.import_module('sweep_checks.arm_depth')
    monkeypatch.setattr(depth, 'get_arm_obstacles', lambda env: (torch.full((2, 1, 3), 1000.), torch.tensor([False, True])))
    robot = NS(joint_names=list(sweep.JOINT_NAMES), data=NS(joint_pos=torch.zeros(2, 17), joint_vel=torch.zeros(2, 17),
               root_lin_vel_b=torch.zeros(2, 3), root_ang_vel_b=torch.zeros(2, 3),
               root_link_quat_w=torch.tensor([[1., 0., 0., 0.]]).repeat(2, 1)))
    env = NS(device='cpu', step_dt=.2, scene={'robot': robot},
             command_manager=NS(get_term=lambda _: NS(replan_blocked=lambda x: x)))
    proposed = torch.tensor([[.7, -.2, .25]]).repeat(2, 1)
    result = sweep.project_velocity(env, proposed, torch.zeros_like(proposed), torch.full_like(proposed, .5),
                                    limits, torch.zeros(2, dtype=torch.bool))
    torch.testing.assert_close(result[0], torch.zeros(3))
    torch.testing.assert_close(result[1], proposed[1])
    sweep.reset_sweep(env, [0])
    assert env._arm_sweep_decision['choice'].tolist() == [3, 0]
    assert env._arm_turn.tolist() == [0, 0]


def test_guard_preserves_actual_setpoints_and_checks_delayed_braking():
    v = torch.tensor([[.8, 0., 0.], [.45, -.18, .2]])
    alpha = torch.tensor([[.5, .5, .5], [.3, .6, .2]])
    original, executed, motion = sweep.velocity_rollout(v, v, alpha, v, limits, .2)
    targets, first, paths = sweep.velocity_rollout(v, v, alpha, v, limits, .2, with_braking=True)
    torch.testing.assert_close(targets, original)
    torch.testing.assert_close(first, executed)
    torch.testing.assert_close(paths[:, :6], motion)
    # The slower response travels farther under a brake. Waiting a tick to
    # brake travels farther still, but stops short of continuing at full speed.
    x = paths[0, :, -1, 0]
    assert x[3] < x[9] < x[6] < x[0]
    assert first[1, 0, 1] < 0


def test_guard_uses_only_previous_predictions_for_the_same_arm_and_episode():
    env = NS()
    valid = torch.ones(3, dtype=torch.bool)
    v = torch.zeros(3, 3)
    nodes = torch.zeros(3, 9, 2, 4, 3)
    nodes[:, 2, 0, 3, 0] = .17
    assert not sweep._tracking_margin(env, nodes, v, v, valid).any()
    sweep.reset_sweep(env, [0])
    valid[2] = False
    reserve = sweep._tracking_margin(env, nodes, v, v, valid)
    assert 0 < reserve[1, 0] <= .11 and reserve[1, 1] == 0
    assert not reserve[[0, 2]].any()
    valid[2] = True
    assert not sweep._tracking_margin(env, nodes, v, v, valid)[2].any()


def test_guard_recovers_only_after_one_second_and_rechecks_each_turn(monkeypatch):
    n = 8
    depth = importlib.import_module('sweep_checks.arm_depth')
    valid = torch.ones(n, dtype=torch.bool)
    monkeypatch.setattr(depth, 'get_arm_obstacles', lambda env: (torch.zeros(n, 1, 3), valid.clone()))
    # During the first second only a brake is feasible. Once both turns
    # become feasible a brake still wins the normal clearance ranking.
    margins = torch.zeros(n, 12)
    margins[:, [3, 9]] = .30
    monkeypatch.setattr(sweep, 'sweep_clearance', lambda *a, **kw: (margins, margins, margins[:, 3]))
    robot = NS(joint_names=list(sweep.JOINT_NAMES), data=NS(joint_pos=torch.zeros(n, 17), joint_vel=torch.zeros(n, 17),
               root_lin_vel_b=torch.zeros(n, 3), root_ang_vel_b=torch.zeros(n, 3),
               root_link_quat_w=torch.tensor([[1., 0., 0., 0.]]).repeat(n, 1)))
    route = torch.tensor([[0., 1.]]).repeat(n, 1)
    route[1, 1] = -1.
    route[7] = torch.tensor([1., 0.])
    goal = NS(waypoint_observation=lambda **kw: route, replan_blocked=lambda x: x)
    env = NS(device='cpu', step_dt=.2, scene={'robot': robot}, command_manager=NS(get_term=lambda _: goal),
             cfg=NS(arm_guard_enabled=True, path_recovery_enabled=True))
    hold, terminal = torch.zeros_like(valid), torch.zeros_like(valid)
    proposed = torch.tensor([[.7, -.2, .25]]).repeat(n, 1)
    previous = torch.tensor([[.04, -.02, .0]]).repeat(n, 1)

    def step():
        return sweep.project_velocity(env, proposed, previous, torch.full_like(proposed, .5),
                                      limits, hold, terminal=terminal)

    for _ in range(5):
        assert not step().any()
        assert not env._arm_sweep_decision['recovery_turn'].any()
    margins[:, [4, 5, 10, 11]] = .05
    margins[2, 10] = .044  # Left turn clears the ongoing sweep but cannot stop safely.
    margins[3] = 0.
    valid[4], hold[5], terminal[6] = False, True, True
    margins[7, [2, 8]] = .05  # Aligned with the path. Crawling now beats waiting.
    action = step()
    assert env._arm_turn.tolist() == [4, 5, 3, 3, 3, 3, 3, 2]
    assert env._arm_sweep_decision['recovery_turn'].tolist() == [True, True] + [False] * 6
    torch.testing.assert_close(action[:2], torch.tensor([[0., 0., .85], [0., 0., -.85]]))
    torch.testing.assert_close(action[7], proposed[7] * .25)
    torch.testing.assert_close(env._arm_sweep_decision['predicted_command'][:2], (previous[:2] + action[:2]) / 2)
    sweep.reset_sweep(env, [0])
    step()
    assert env._arm_turn[:2].tolist() == [3, 5]
    margins[1, 5] = .01
    step()
    assert env._arm_turn[1] == 3
