"""Seven explicit navigation rewards. All event scales are actual final rewards.

Continuous rates are multiplied by RewardManager's dt normally. Metre progress,
success events and action differences divide by dt to avoid an extra dt factor.
"""
import math
import torch

from .room_commands import RoomNavigationGoalCommand
from .navigation_contract import NavigationContractConfig


FRONT_BRAKE_WARNING_DISTANCE_M = 1.5


class SimpleNavigationGoalCommand(RoomNavigationGoalCommand):
    def _resample_command(self, env_ids):
        super()._resample_command(env_ids)
        ids = (torch.arange(self.num_envs, device=self.device)[env_ids] if isinstance(env_ids, slice)
               else torch.as_tensor(env_ids, device=self.device, dtype=torch.long))
        if not hasattr(self, "simple7_goal_yaw"):
            self.simple7_goal_yaw = torch.zeros(self.num_envs, device=self.device)
            self.simple7_has_yaw = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
            self.simple7_previous_geo = torch.zeros(self.num_envs, device=self.device)
            self.simple7_stall_geo = torch.zeros_like(self.simple7_previous_geo)
            self.simple7_progress_step = torch.zeros_like(self.simple7_previous_geo, dtype=torch.long)
            self.simple7_paid = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
            self.simple7_upper_violation = torch.zeros_like(self.simple7_paid)
        self.simple7_goal_yaw[ids] = torch.rand(len(ids), device=self.device) * (2 * math.pi) - math.pi
        probability = float(getattr(self.cfg, "simple7_goal_yaw_probability", 0.5))
        if not 0 <= probability <= 1:
            raise ValueError("simple7_goal_yaw_probability must be in [0,1]")
        self.simple7_has_yaw[ids] = torch.rand(len(ids), device=self.device) < probability
        self.simple7_previous_geo[ids] = self.geo_distance_to_goal[ids]
        self.simple7_stall_geo[ids] = self.simple7_previous_geo[ids]
        self.simple7_progress_step[ids] = self.env.common_step_counter
        self.simple7_paid[ids] = False
        self.simple7_upper_violation[ids] = False
        if not hasattr(self, "simple7_collision_violation"):
            self.simple7_collision_violation = torch.zeros_like(self.simple7_paid)
        self.simple7_collision_violation[ids] = False
        manager = getattr(self.env, "action_manager", None)
        if manager is not None:
            action = manager.get_term("velocity_command")
            governor = getattr(action, "simple_navigation_controller", None)
            if governor is not None:
                governor.reset(ids)

    def set_final_yaw(self, env_ids, yaw=None):
        """Explicit optional world-frame yaw; yaw=0 is a real target, not absent."""
        if yaw is None:
            self.simple7_has_yaw[env_ids] = False
        else:
            value = torch.as_tensor(yaw, device=self.device, dtype=self.simple7_goal_yaw.dtype)
            torch._assert_async(torch.isfinite(value).all())
            self.simple7_goal_yaw[env_ids] = value
            self.simple7_has_yaw[env_ids] = True
        self.env.action_manager.get_term("velocity_command").simple_navigation_controller.reset(env_ids)


def goal_inputs(env):
    command = env.command_manager.get_term("robot_goal")
    robot = command.robot
    data = robot.data
    delta = command.goal_position_world - data.root_pos_w
    q = data.root_quat_w
    yaw = torch.atan2(2 * (q[:, 0] * q[:, 3] + q[:, 1] * q[:, 2]),
                      1 - 2 * (q[:, 2].square() + q[:, 3].square()))
    expected_z = (command.goal_position_world[:, 2] - 0.5
                  + data.default_root_state[:, 2] + 0.05)
    return dict(distance=delta[:, :2].norm(dim=1), yaw=yaw,
                goal_yaw=command.simple7_goal_yaw, has_yaw=command.simple7_has_yaw,
                measured_xy=data.root_lin_vel_b[:, :2], measured_wz=data.root_ang_vel_b[:, 2],
                height_ok=(data.root_pos_w[:, 2] - expected_z).abs()
                          < command.cfg.room_goal_height_tolerance)


def collision_free_arrival_enabled(env):
    criteria = getattr(getattr(env, "cfg", None), "navigation_success_criteria", {})
    return isinstance(criteria, dict) and criteria.get("mode") == "collision_free_arrival"


def collision_failure_enabled(env):
    config = getattr(getattr(env, "cfg", None), "navigation_collision_failure", None)
    return isinstance(config, dict) and config.get("enabled") is True


def collision_termination(env):
    """End the current episode at the first navigation-step contact detection."""
    state = snapshot(env)
    result = state["collision"]
    # Earlier trunk/fall/timeout terms already updated the legacy goal tracker.
    # Record newly terminating limb contacts once, even if diagnostics/rewards
    # query this same terminal step again.
    if not state.get("recorded_collision", False):
        tracker = getattr(env.command_manager.get_term("robot_goal"), "goal_reached_buffer", None)
        ids = (result & ~env.termination_manager.terminated).nonzero(as_tuple=True)[0]
        if tracker is not None and ids.numel():
            tracker.add(torch.zeros_like(result, dtype=torch.float), ids)
        state["recorded_collision"] = True
    return result


def collision_cost(env):
    """One Boolean event, regardless of how many links touched; dt-invariant cost."""
    return snapshot(env)["collision"].float() / env.step_dt


def _upper_contact_force(env, side=None):
    cache_key = "_simple7_upper_indices" if side is None else f"_simple7_{side}_upper_indices"
    cached = getattr(env, cache_key, None)
    sensor = env.scene.sensors["contact_forces"]
    if cached is None:
        ids = [i for i, name in enumerate(sensor.body_names)
               if (side is None or name.startswith(f"{side}_"))
               and any(part in name for part in ("shoulder", "elbow", "wrist"))]
        cached = torch.tensor(ids, device=env.device, dtype=torch.long)
        setattr(env, cache_key, cached)
    if cached.numel() == 0:
        return torch.zeros(env.num_envs, device=env.device, dtype=torch.float32)
    return sensor.data.net_forces_w_history[:, :, cached].norm(dim=-1).amax(dim=(1, 2))


def _upper_contact(env, side=None):
    return _upper_contact_force(env, side) > 1.0


@torch.no_grad()
def snapshot(env):
    from .room_low_obstacle_rewards_v2 import _snapshot
    from .room_avoidance import _boundary_snapshot
    key = env.common_step_counter
    cached = getattr(env, "_simple7_step", None)
    if cached is not None and cached[0] == key:
        return cached[1]
    command = env.command_manager.get_term("robot_goal")
    action = env.action_manager.get_term("velocity_command")
    diagnostics = _snapshot(env)
    boundary = _boundary_snapshot(env)
    upper = _upper_contact(env)
    base_contact = (env.termination_manager.get_term("base_contact") if collision_failure_enabled(env)
                    else torch.zeros_like(upper))
    collision = ((diagnostics["leg_collision"] | upper | base_contact) if collision_failure_enabled(env)
                 else torch.zeros_like(upper))
    guided = getattr(getattr(env, "cfg", None), "navigation_guided", None)
    if isinstance(guided, dict) and guided.get("enabled"):
        # Copy simultaneous events before automatic resets clear the sensor and
        # termination buffers. Episode-level violation history is not a label.
        env._guided_contacts = (key, torch.stack((
            _upper_contact(env, "left"), _upper_contact(env, "right"),
            diagnostics["leg_collision"], base_contact,
        ), dim=-1))
    command.simple7_upper_violation |= upper
    inputs = goal_inputs(env)
    controller = action.simple_navigation_controller
    active, stopped, aligned, error = controller.goal_conditions(**inputs)
    if collision_free_arrival_enabled(env):
        if not collision_failure_enabled(env):
            raise RuntimeError("Collision-free arrival requires collision termination to be enabled.")
        history = getattr(command, "simple7_collision_violation", torch.zeros_like(collision))
        history = history | collision | diagnostics["episode_leg_contact"] | command.simple7_upper_violation
        command.simple7_collision_violation = history
        # Arrival uses this physics step's pose. Controller.ready describes a
        # previous control update, so it must not delay or invalidate arrival.
        reached = (inputs["distance"] <= command.cfg.at_goal_threshold) & inputs["height_ok"]
        collision = history
        unsafe_now = collision | boundary["outside_bounds"]
        safe_episode = ~collision & ~boundary["outside_bounds"]
    else:
        reached = controller.ready & active & stopped & aligned
        unsafe_now = diagnostics["geometry_violation"] | diagnostics["leg_collision"] | upper | boundary["nonfloor_violation"] | collision
        safe_episode = ~(diagnostics["episode_geometry_violation"] | diagnostics["episode_leg_contact"]
                         | command.simple7_upper_violation | boundary["episode_nonfloor_violation"])
    # Read this after earlier fall/contact/timeout terms; explicit boundary and
    # height checks also cover terms later in the manager's order.
    safe_episode &= ~env.termination_manager.terminated & ~collision
    success = reached & safe_episode
    success_pulse = success & ~command.simple7_paid
    command.simple7_paid |= success
    terrain = env.scene.terrain
    origins = terrain.terrain_origins[terrain.terrain_levels, terrain.terrain_types]
    local_xy = command.robot.data.root_pos_w[:, :2] - origins[:, :2]
    current_geo = command._geodesic.sample_distance(command.geo_field, local_xy)
    delta_geo = (command.simple7_previous_geo - current_geo).clamp(-2.0, 2.0)
    delta_geo = torch.where(torch.isfinite(delta_geo), delta_geo, torch.zeros_like(delta_geo))
    command.simple7_previous_geo.copy_(current_geo)
    # Current-pose field sampling aligns this progress with this physics
    # interval; unlike the legacy command-published delta it is not one step late.
    delta_geo = torch.where(unsafe_now & (delta_geo > 0), torch.zeros_like(delta_geo), delta_geo)
    if isinstance(guided, dict) and guided.get("enabled"):
        # Follow the same one-metre lookahead as the actor, including turns
        # away from the final bearing. Interpolation clamps at the goal.
        lookahead = command._interpolate_path_points(command.path_progress[:, None] + guided["heading_lookahead_m"])
        direction = lookahead[:, 0] - local_xy
    else:
        direction = command.goal_position_world[:, :2] - command.robot.data.root_pos_w[:, :2]
    bearing = torch.atan2(direction[:, 1], direction[:, 0])
    heading_cos = torch.cos(bearing - inputs["yaw"])
    # No movement bonuses while the independent terminal controller owns motion.
    delta_geo = torch.where(active, torch.zeros_like(delta_geo), delta_geo)
    value = dict(diagnostics=diagnostics, boundary=boundary, upper_contact=upper,
                 base_contact=base_contact, collision=collision,
                 unsafe_now=unsafe_now, safe_episode=safe_episode, reached=reached,
                 success=success, success_pulse=success_pulse,
                 terminal=active, heading_cos=heading_cos, delta_geo=delta_geo,
                 yaw_error=error)
    if getattr(getattr(env, "cfg", None), "navigation_failure_diagnostics", False):
        from .failure_diagnostics import observe_step
        observe_step(env, value)
    env._simple7_step = (key, value)
    return value


def goal_reached(env):
    from .room_avoidance import _record_goal_result
    state = snapshot(env)
    _record_goal_result(env, state, state["success"], success=True)
    return state["success"]


def unsafe_goal(env):
    from .room_avoidance import _record_goal_result
    state = snapshot(env)
    result = state["reached"] & ~state["safe_episode"]
    _record_goal_result(env, state, result, success=False)
    return result


def distance_progress(env):
    return snapshot(env)["delta_geo"] / env.step_dt


def stall_cost(env, grace_s=3.0, progress_m=0.15, ramp_s=2.0):
    """Rate in [0, 1] for time without a new geodesic progress milestone."""
    if not (0 <= grace_s < math.inf and 0 < progress_m < math.inf and 0 < ramp_s < math.inf):
        raise ValueError("Require finite grace_s >= 0, progress_m > 0 and ramp_s > 0")
    state = snapshot(env)
    command = env.command_manager.get_term("robot_goal")
    # snapshot samples the current pose on the goal's field. Replanning can
    # change path coordinates, but cannot erase a milestone or credit a retreat.
    distance = command.simple7_previous_geo
    milestone = command.simple7_stall_geo
    last_step = command.simple7_progress_step
    valid = torch.isfinite(distance) & (distance >= 0)
    advanced = valid & ((distance <= milestone - progress_m) | ~torch.isfinite(milestone))
    milestone.copy_(torch.where(advanced, distance, milestone))
    last_step.copy_(torch.where(advanced, env.common_step_counter, last_step))
    elapsed = (env.common_step_counter - last_step) * env.step_dt
    cost = ((elapsed - grace_s) / ramp_s).clamp(0.0, 1.0)
    exempt = state["collision"] | state["reached"] | state["terminal"] | env.termination_manager.dones
    return torch.where(valid & ~exempt, cost, 0.0)


def heading_progress(env):
    state = snapshot(env)
    return state["delta_geo"].clamp_min(0) * state["heading_cos"] / env.step_dt


def _fall_flags(env):
    """Return fall and severe-drop termination flags."""
    tm = env.termination_manager

    contact = tm.get_term("base_contact")
    pitch = tm.get_term("large_pitch_angle")
    drop = tm.get_term("drop_termination")

    fall = contact | pitch | drop
    return fall, drop


def safety_cost(env):
    """Obstacle safety cost, excluding fall penalties."""
    state = snapshot(env)
    diagnostics = state["diagnostics"]

    contact = diagnostics["leg_collision"] | state["upper_contact"]

    rate = torch.maximum(
        2.0 * diagnostics["geometry_clearance_cost"],
        6.0 * diagnostics["geometry_intrusion_cost"],
    )
    rate = torch.maximum(rate, 6.0 * contact.float())

    # Preserve penalties for other non-timeout failures.
    # Falls are handled separately by fall_cost.
    fall, _ = _fall_flags(env)
    other_failure = env.termination_manager.terminated & (~fall)

    rate = torch.maximum(rate, 100.0 * other_failure.float())
    if collision_failure_enabled(env):
        # The dedicated one-shot collision reward owns this terminal event.
        # Do not also stack the old contact/geometry/terminal safety cost.
        rate = torch.where(snapshot(env)["collision"], torch.zeros_like(rate), rate)
    return rate


def near_obstacle_cost(env, warning_distance=0.25, full_penalty_distance=0.05):
    """Smoothly penalize entering the near-obstacle warning band.

    The geometry diagnostics are privileged training feedback.  The warning
    starts at 25 cm from the nearest modeled obstacle and saturates at 5 cm,
    giving the policy a gradient before contact.  The terminal collision event
    keeps ownership of the one-shot collision penalty, so this term does not
    stack on the collision step.
    """
    warning_distance = float(warning_distance)
    full_penalty_distance = float(full_penalty_distance)
    if not 0.0 <= full_penalty_distance < warning_distance:
        raise ValueError("Require 0 <= full_penalty_distance < warning_distance")
    state = snapshot(env)
    distance = state["diagnostics"]["minimum_clearance_m"]
    value = ((warning_distance - distance) /
             (warning_distance - full_penalty_distance)).clamp(0.0, 1.0)
    value = torch.nan_to_num(value, nan=0.0, posinf=0.0, neginf=1.0).square()
    return torch.where(state["collision"], torch.zeros_like(value), value)


def _front_obstacle_risk(clearance, warning_distance, stop_distance):
    """Map forward obstacle clearance to a braking risk in [0, 1]."""
    warning_distance = float(warning_distance)
    stop_distance = float(stop_distance)
    if not 0.0 <= stop_distance < warning_distance:
        raise ValueError("Require 0 <= stop_distance < warning_distance")
    risk = ((warning_distance - clearance) / (warning_distance - stop_distance)).clamp(0.0, 1.0)
    return torch.nan_to_num(risk, nan=0.0, posinf=0.0, neginf=1.0)


def front_obstacle_brake_cost(env, warning_distance=FRONT_BRAKE_WARNING_DISTANCE_M, stop_distance=0.35,
                              minimum_forward_speed=0.05, clear_forward_speed=0.8):
    """Penalize forward motion while an obstacle is directly ahead.

    The clearance is privileged geometric training feedback. At the warning
    distance normal forward motion is allowed; near the stop distance only a
    small residual forward speed is tolerated. Lateral bypass motion remains
    available.
    """
    minimum_forward_speed = float(minimum_forward_speed)
    clear_forward_speed = float(clear_forward_speed)
    if (minimum_forward_speed < 0.0 or clear_forward_speed <= minimum_forward_speed):
        raise ValueError("Forward-speed limits must satisfy 0 <= minimum < clear")
    state = snapshot(env)
    velocity = env.scene["robot"].data.root_lin_vel_b[:, 0].clamp_min(0.0)
    clearance = state["diagnostics"].get("front_clearance_m")
    if clearance is None:
        clearance = torch.full_like(velocity, float("inf"))
    risk = _front_obstacle_risk(clearance, warning_distance, stop_distance)
    allowed = minimum_forward_speed + (clear_forward_speed - minimum_forward_speed) * (1.0 - risk)
    value = risk * torch.relu(velocity - allowed).square()
    return torch.where(state["collision"] | state["terminal"], torch.zeros_like(value), value)


def upper_contact_warning_cost(env, warning_force=0.15, terminal_force=1.0,
                               warning_distance=0.30, full_penalty_distance=0.10,
                               max_closing_speed=0.8):
    """Penalize low arm clearance, rapid approach, and light contact."""
    if not 0.0 <= warning_force < terminal_force or not math.isfinite(terminal_force):
        raise ValueError("Require 0 <= warning_force < terminal_force")
    if not 0.0 <= full_penalty_distance < warning_distance or not math.isfinite(warning_distance):
        raise ValueError("Require 0 <= full_penalty_distance < warning_distance")
    if not math.isfinite(max_closing_speed) or max_closing_speed <= 0.0:
        raise ValueError("Require a positive, finite max_closing_speed")

    state = snapshot(env)
    diagnostics = state["diagnostics"]
    force = _upper_contact_force(env)
    distance = diagnostics.get("arm_clearance_all_m")
    if distance is None:
        distance = torch.full_like(force, float("inf"))
    previous_distance = diagnostics.get("previous_arm_clearance_m", distance)

    risk = ((warning_distance - distance) /
            (warning_distance - full_penalty_distance)).clamp(0.0, 1.0).nan_to_num(nan=0.0)
    clearance_cost = 0.4 * risk.square() + 0.6 * risk.pow(4)
    closing_speed = ((previous_distance - distance) / env.step_dt).clamp(0.0, max_closing_speed)
    valid_speed = torch.isfinite(previous_distance) & torch.isfinite(distance)
    closing_speed = torch.where(valid_speed, closing_speed, torch.zeros_like(closing_speed))
    closing_cost = risk * (closing_speed / max_closing_speed).square()
    force_risk = ((force - warning_force) /
                  (terminal_force - warning_force)).clamp(0.0, 1.0).nan_to_num(nan=0.0)
    force_cost = force_risk.square()

    value = (0.55 * clearance_cost + 0.25 * closing_cost + 0.20 * force_cost).clamp(0.0, 1.0)
    return torch.where(state["collision"], torch.zeros_like(value), value)


def arm_ttc_cost(env, warning_distance=0.30, horizon_s=0.40):
    """Use segment closure for the arm sweep profile, forward TTC for the baseline."""
    if not (0 < warning_distance < math.inf and 0 < horizon_s < math.inf):
        raise ValueError("Require finite positive arm warning distance and TTC horizon")
    state = snapshot(env)
    diagnostics = state["diagnostics"]
    if getattr(getattr(env, 'cfg', None), 'arm_sweep_enabled', False):
        # A stationary near wrist must not mask the opposite arm swinging in.
        d = diagnostics['arm_segment_clearance_m']
        prev = diagnostics['previous_arm_segment_clearance_m']
        finite = torch.isfinite(prev) & torch.isfinite(d)
        approach = torch.where(finite, (prev - d) / env.step_dt, 0.).clamp(0., 1.5)
        warning = warning_distance + horizon_s * approach
        proximity = (1. - d / warning).clamp(0., 1.)
        risk = (proximity * (approach / .8).clamp_max(1.)).square()
        cost = torch.where(finite, risk, 0.).amax(-1)
        return torch.where(state['collision'], 0., cost)
    distance = diagnostics["arm_clearance_all_m"]
    previous = diagnostics["previous_arm_clearance_m"]
    closing = ((previous - distance) / env.step_dt).clamp(0.0, 1.5)
    active = (torch.isfinite(previous) & torch.isfinite(distance) & (distance < warning_distance)
              & (closing > 0.05) & ~state["collision"])
    ttc = distance.clamp_min(0.0) / closing.clamp_min(0.05)
    risk = (1.0 - ttc / horizon_s).clamp(0.0, 1.0)
    speed = env.scene["robot"].data.root_lin_vel_b[:, 0].clamp(0.0, 0.8) / 0.8
    value = risk.square() * speed.square()
    return torch.where(active, value, torch.zeros_like(value))


def fall_cost(env):
    """One-shot fall penalty; severe drops count twice."""
    fall, drop = _fall_flags(env)

    # RewardManager multiplies by step_dt.
    # Divide by step_dt for a terminal one-shot cost.
    cost = (fall.float() + drop.float()) / env.step_dt
    if collision_failure_enabled(env):
        # Collision has outcome priority; one event gets one large failure cost.
        cost = torch.where(snapshot(env)["collision"], torch.zeros_like(cost), cost)
    return cost


def time_cost(env):
    return torch.ones(env.num_envs, device=env.device)


def nonforward_cost(env):
    """Penalize actual lateral and backward motion throughout navigation.

    The high-level policy keeps its three-action ``[vx, vy, wz]`` interface so
    it can still learn the action distribution used by the deployed model. The
    reward makes ``vy`` costly in both clear space and obstacle bypasses, which
    teaches the policy to turn with ``wz`` and then advance with ``vx``.
    """
    state = snapshot(env)
    velocity = env.scene["robot"].data.root_lin_vel_b[:, :2]
    lateral_cost = (velocity[:, 1] / 0.5).square()
    backward_cost = (velocity[:, 0].clamp_max(0.0) / 0.8).square()
    value = lateral_cost + 0.25 * backward_cost
    gate = ~state["terminal"] & (velocity.norm(dim=1) > 0.1)
    return torch.where(gate, value, torch.zeros_like(value))


def success_bonus(env):
    return snapshot(env)["success_pulse"].float() / env.step_dt


def command_smoothness(env):
    action = env.action_manager.get_term("velocity_command")
    cfg = action.simple_navigation_controller.config
    scale = action.processed_actions.new_tensor([cfg.planar_speed_limit, cfg.max_lateral_speed, cfg.max_yaw_rate])
    value = ((action.processed_actions - action.simple_previous_command) / scale).abs().sum(dim=1)
    # Terminal corrections are owned by the common controller, not the actor.
    return torch.where(snapshot(env)["terminal"], torch.zeros_like(value), value) / env.step_dt
