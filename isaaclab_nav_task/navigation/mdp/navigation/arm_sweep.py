"""Optional speed filter for the 5 Hz G1 policy. No terrain or contact inputs."""
from __future__ import annotations

import torch

from .g1_upper_fk import JOINT_NAMES, arm_fk, arm_nodes_from_joints, _rotate


def arm_nodes(robot):
    return arm_nodes_from_joints(robot)


def velocity_rollout(nominal, previous, alpha, measured, limits, dt, *, with_braking=False, pivot=None):
    """Six SI setpoints, four actual controller updates, eight predicted poses.

    Each row starts from the last *executed* command. The brake is a zero
    target, not an instantaneous zero velocity. The first pose interval also
    includes the measured motion, which can differ from the command after a push.
    With braking, poses 6:12 cover issuing each proposal once and then braking.
    """
    slower = nominal * .60
    crawl = nominal * .25
    turn = crawl.clone()
    turn[:, 0].clamp_(max=.12)
    if pivot is not None:
        # Replace only the two recovery turns, before simulating the filter and
        # braking. Residual translation from earlier commands is still swept.
        turn[:, :2] = torch.where(pivot[:, None], 0., turn[:, :2])
    left, right = turn.clone(), turn.clone()
    left[:, 2], right[:, 2] = .85, -.85
    targets = torch.stack((nominal, slower, crawl, torch.zeros_like(nominal), left, right), 1)
    desired = torch.cat((targets, targets), 1) if with_braking else targets
    braking = (desired == 0).all(-1)
    filtered = previous[:, None]
    outputs = []
    for step in range(4):
        if with_braking and step == 1:
            desired = torch.cat((targets, torch.zeros_like(targets)), 1)
            braking = (desired == 0).all(-1)
        blend = alpha[:, None] * filtered + (1. - alpha[:, None]) * desired
        xy = torch.stack((blend[..., 0].clamp(0., limits.planar_speed_limit),
                          blend[..., 1].clamp(-limits.max_lateral_speed, limits.max_lateral_speed)), -1)
        xy = xy / (xy.norm(dim=-1, keepdim=True) / limits.planar_speed_limit).clamp_min(1.)
        wz = blend[..., 2].clamp(-limits.max_yaw_rate, limits.max_yaw_rate)
        xy = torch.where((braking & (xy.norm(dim=-1) <= .01))[..., None], 0., xy)
        wz = torch.where(braking & (wz.abs() <= .01), 0., wz)
        filtered = torch.cat((xy, wz[..., None]), -1)
        outputs.append(filtered)
    commands = torch.stack(outputs, 2)
    first = commands[:, :6, 0]
    if with_braking:
        # In the contingency, allow one extra half-interval of body tracking
        # lag. It changes the motion estimate, never the controller's setpoint.
        stopping = commands[:, 6:]
        prior = torch.cat((measured[:, None, None].expand(-1, 6, 1, -1), stopping[:, :, :-1]), 2)
        commands = torch.cat((commands[:, :6], .5 * (prior + stopping)), 1)
    start = torch.cat((measured[:, None, None].expand(-1, commands.size(1), 1, -1), commands[:, :, :-1]), 2)
    # Linear response over each NAV interval. The low-pass recurrence above
    # is exact; the physical tracking dynamics here are an approximation.
    mid = (commands + start) * .5
    twist = torch.stack(((start + mid) * .5, (mid + commands) * .5), dim=3).flatten(2, 3)
    dx, dy, dyaw = (twist * (dt / 2.)).unbind(-1)
    yaw = dyaw.cumsum(-1)
    c, s = (yaw - dyaw * .5).cos(), (yaw - dyaw * .5).sin()
    pose = torch.stack(((c * dx - s * dy).cumsum(-1), (s * dx + c * dy).cumsum(-1), yaw), -1)
    return targets, first, pose


def _arm_spheres(nodes):
    """Cover both arm segments between joints, the wrists and the offset hand mesh."""
    shoulder, elbow, wrist, hand = nodes.unbind(-2)
    centers = torch.stack((shoulder, (shoulder + elbow) * .5, elbow,
                           (elbow + wrist) * .5, wrist, hand), -2)
    # Inflate the midpoints by the half sample spacing (Pythagorean guard).
    upper = ((shoulder - elbow).square().sum(-1) / 16 + .12**2).sqrt()
    fore = ((elbow - wrist).square().sum(-1) / 16 + .10**2).sqrt()
    r = torch.stack((upper.clamp_min(.14), upper, torch.maximum(upper, fore),
                     fore, fore.clamp_min(.13), torch.full_like(fore, .09)), -1)
    return centers.flatten(-3, -2), r.flatten(-2)


def _tracking_margin(env, nodes, measured, previous, valid):
    """Per-arm uncertainty, in metres, from observations available before the action."""
    # Compare in heading-aligned body coordinates so translation and yaw are
    # not counted twice. Index 2 is one NAV tick, not the end of the rollout.
    hands = nodes[:, 0, :, 2:]
    if not hasattr(env, '_arm_next_hands'):
        env._arm_next_hands = torch.zeros_like(hands)
        env._arm_prediction_valid = torch.zeros_like(valid)
    error = (hands - env._arm_next_hands).norm(dim=-1).amax(-1)
    error = torch.where(env._arm_prediction_valid[:, None], error, 0.)
    env._arm_next_hands = nodes[:, 2, :, 2:].clone()
    env._arm_prediction_valid = valid.clone()
    # Ignore ordinary gait oscillation. The yaw residual acts at an estimated
    # 0.4 m lever arm. Cap the reserve and ramp it up over the first NAV tick.
    delta = measured - previous
    drift = (delta[:, :2].norm(dim=-1) - .25).clamp_min(0.) + .4 * (delta[:, 2].abs() - .3).clamp_min(0.)
    reserve = (.12 * drift[:, None] + .6 * (error - .06).clamp_min(0.)).clamp_max(.11)
    return torch.where(valid[:, None], reserve, 0.)


def sweep_clearance(poses, points, nodes, *, reserve=None):
    """Continuous piecewise-linear sweep bound between successive FK samples."""
    centers, radii = _arm_spheres(nodes)
    x, y, yaw = poses.unbind(-1)
    c, s = yaw[..., None].cos(), yaw[..., None].sin()
    ax, ay, az = centers[:, None, 1:].unbind(-1)
    moved = torch.stack((x[..., None] + c * ax - s * ay, y[..., None] + s * ax + c * ay,
                         az.expand_as(c * ax)), -1)
    initial = centers[:, None, :1].expand(-1, moved.size(1), -1, -1, -1)
    path = torch.cat((initial, moved), 2)
    # Bound allocations independently of the number of parallel environments.
    mins = []
    for query, cloud in zip(path.split(32), points.split(32)):
        distances = torch.cdist(query.flatten(1, 3), cloud)
        mins.append(distances.amin(-1).view(query.shape[:-1]))
        del distances
    margin = torch.cat(mins, 0) - radii[:, None]
    if reserve is not None:
        ramp = (torch.arange(nodes.size(1), device=nodes.device, dtype=nodes.dtype) * .5).clamp_max(1.)
        margin -= ramp[None, None, :, None] * reserve.repeat_interleave(6, dim=1)[:, None, None]
    guard = (path[:, :, 1:] - path[:, :, :-1]).norm(dim=-1) * .5
    swept = torch.minimum(margin[:, :, 1:], margin[:, :, :-1]) - guard
    return swept.amin(dim=(-1, -2)), margin[:, :, -1].amin(-1), margin[:, 0, 0].amin(-1)


def choose_action(clearance, final, valid, nominal, previous_choice, margin=.045, *,
                  recovery=None, poses=None):
    """Preserve a safe proposal; otherwise select one feasible alternative."""
    safe = (clearance >= margin) & valid[:, None]
    # Break ties in favour of continued motion, then the previous turn. No
    # averaging of opposing turning commands, even for exactly equal costs.
    preference = nominal.new_tensor([1., .14, .07, -.08, .02, .02])
    score = clearance.clamp(max=.20) + .35 * final.clamp(max=.30) + preference
    score[:, 4] += .02 * (previous_choice == 4) + .015 * nominal[:, 2]
    score[:, 5] += .02 * (previous_choice == 5) - .015 * nominal[:, 2]
    choice = torch.where(safe, score, -torch.inf).argmax(dim=-1)
    if recovery is not None:
        active, bearing = recovery
        # At 0.4 s compare both turns against *braking*, including residual yaw.
        # cos handles wraparound at +/-pi. Avoid oscillating near alignment.
        alignment = (bearing[:, None] - poses[:, 3:6, 3, 2]).cos()
        gain = alignment[:, 1:] - alignment[:, :1]
        helpful = safe[:, 4:6] & (gain > 1e-4)
        turn = torch.where(helpful, gain, -torch.inf).argmax(-1) + 4
        pivot = active & (bearing.abs() > .20)
        # If already lined up, allow a safe forward proposal to beat a brake
        # with a higher clearance score. Never invent a translation command.
        direction = torch.stack((bearing.cos(), bearing.sin()), -1)
        advance = ((poses[:, :3, -1, :2] - poses[:, 3:4, -1, :2]) * direction[:, None]).sum(-1)
        moving = safe[:, :3] & (advance > .01)
        move = torch.where(moving, advance, -torch.inf).argmax(-1)
        choice = torch.where(active & (choice == 3) & moving.any(-1), move, choice)
        choice = torch.where(pivot & helpful.any(-1), turn, choice)
        # When a pivot would steer away from the route, wait if stopping is feasible.
        choice = torch.where(pivot & ~helpful.any(-1) & (choice >= 4) & safe[:, 3], 3, choice)
    blocked = ~safe.any(-1)
    return torch.where(blocked, 3, choice), blocked


def _level(q, vectors):
    """Root axes to gravity-aligned, current-heading axes (wxyz)."""
    world = _rotate(q[:, None], vectors)
    w, x, y, z = q.unbind(-1)
    yaw = torch.atan2(2 * (w*z + x*y), 1 - 2 * (y*y + z*z))[:, None]
    c, s = yaw.cos(), yaw.sin()
    a, b, h = world.unbind(-1)
    return torch.stack((c*a + s*b, c*b - s*a, h), -1)


@torch.no_grad()
def project_velocity(env, nominal, previous, alpha, limits, override, *, terminal=None):
    from .arm_depth import get_arm_obstacles

    robot = env.scene['robot']
    data = robot.data
    if not hasattr(env, '_arm_joint_order'):
        env._arm_joint_order = torch.tensor([robot.joint_names.index(n) for n in JOINT_NAMES], device=env.device)
        env._arm_turn = torch.zeros_like(override, dtype=torch.long)
        env._arm_blocked_steps = torch.zeros_like(env._arm_turn)
        env._arm_recovering = torch.zeros_like(override)
    points, valid = get_arm_obstacles(env)
    q = data.joint_pos.index_select(1, env._arm_joint_order)
    qd = data.joint_vel.index_select(1, env._arm_joint_order)
    measured = torch.cat((data.root_lin_vel_b[:, :2], data.root_ang_vel_b[:, 2:3]), -1)
    valid &= torch.isfinite(torch.cat((q, qd, measured, nominal), dim=-1)).all(-1)
    # Damped extrapolation avoids projecting one swing at constant speed for
    # the entire horizon. Re-estimate all poses on each navigation step.
    t = torch.arange(9, device=q.device, dtype=q.dtype) * (env.step_dt / 2.)
    advance = .16 * (1 - torch.exp(-t / .16))
    future = q[:, None] + advance[None, :, None] * qd[:, None].clamp(-3., 3.)
    nodes = arm_fk(future.flatten(0, 1)).view(len(q), 9, 2, 4, 3)
    quat = data.root_link_quat_w
    nodes = _level(quat, nodes.flatten(1, 3)).view_as(nodes)
    observed_points = (points.abs().amax(-1) < 10.).sum(-1)
    points = _level(quat, points)
    guard = getattr(getattr(env, 'cfg', None), 'arm_guard_enabled', False)
    goal = env.command_manager.get_term('robot_goal')
    recovery = pivot = None
    if guard and getattr(env.cfg, 'path_recovery_enabled', False):
        # Use the actor's first route point, not a straight line through obstacles.
        waypoint = goal.waypoint_observation(num_waypoints=1, spacing=1., distance_scale=1.,
                                              include_progress=False)[:, :2]
        bearing = torch.atan2(waypoint[:, 1], waypoint[:, 0])
        active = (env._arm_blocked_steps * env.step_dt >= 1.) | env._arm_recovering
        active &= valid & ~override & torch.isfinite(waypoint).all(-1) & (waypoint.norm(dim=-1) > .05)
        if terminal is not None:
            active &= ~terminal
        recovery = (active, bearing)
        pivot = active & (bearing.abs() > .20)
    targets, first, poses = velocity_rollout(nominal.nan_to_num(), previous, alpha, measured, limits,
                                            env.step_dt, with_braking=guard, pivot=pivot)
    diagnostics = {}
    if guard:
        reserve = _tracking_margin(env, nodes, measured, previous, valid)
        both, ends, now = sweep_clearance(poses, points, nodes, reserve=reserve)
        ongoing, stopping = both.chunk(2, dim=1)
        clearance = torch.minimum(ongoing, stopping)
        final = torch.minimum(*ends.chunk(2, dim=1))
        diagnostics = dict(tracking_margin=reserve, ongoing_clearance=ongoing, braking_clearance=stopping)
    else:
        clearance, final, now = sweep_clearance(poses, points, nodes)
    choice, unsafe = choose_action(clearance, final, valid, nominal, env._arm_turn, recovery=recovery, poses=poses)
    if terminal is not None:
        # At arrival only permit the existing terminal controller's turn or a brake.
        choice = torch.where(terminal & (choice != 0), 3, choice)
        override = override | terminal
    else:
        terminal = torch.zeros_like(override)
    choice = torch.where(override & ~terminal, 3, choice)
    blocked = (choice == 3) & ~override
    if recovery is not None:
        # Continue re-checking each tick until aligned, instead of alternating
        # one turn with another full second of braking.
        env._arm_recovering = pivot & (choice >= 4)
        diagnostics['recovery_turn'] = env._arm_recovering.clone()
    env._arm_turn = choice.clone()
    env._arm_blocked_steps = torch.where(blocked & valid, env._arm_blocked_steps + 1, 0)
    # Throttle path refresh to once per second per blocked environment.
    request = blocked & valid & (env._arm_blocked_steps % 5 == 1)
    replanned = goal.replan_blocked(request)
    env._arm_sweep_decision = dict(choice=choice, valid=valid, blocked=blocked, clearance=clearance,
                                   override=override.clone(), no_safe_candidate=unsafe, observed_points=observed_points,
                                   current_clearance=now, replan_requested=request, replanned=replanned,
                                   predicted_command=first[torch.arange(len(q), device=q.device), choice],
                                   **diagnostics)
    return targets[torch.arange(len(q), device=q.device), choice]


@torch.inference_mode()
def reset_sweep(env, ids):
    from .arm_depth import reset_arm_obstacles
    reset_arm_obstacles(env, ids)
    if hasattr(env, '_arm_turn'):
        env._arm_turn[ids] = 0
        env._arm_blocked_steps[ids] = 0
        env._arm_recovering[ids] = False
    if hasattr(env, '_arm_prediction_valid'):
        env._arm_prediction_valid[ids] = False
