"""Controlled arrival/contact scenarios through real managers, never PPO updates."""
import torch


def validate_collision_free_arrival_managers(env):
    from isaaclab_nav_task.navigation.mdp.navigation.simple_navigation_rewards import goal_inputs
    from isaaclab_nav_task.navigation.mdp.navigation.room_low_obstacle_rewards_v2 import _snapshot

    base = env.unwrapped
    assert base.num_envs >= 2
    assert base.cfg.navigation_success_criteria["mode"] == "collision_free_arrival"
    assert "avoidance_unsafe_goal" not in base.termination_manager.active_terms
    command = base.command_manager.get_term("robot_goal")
    action = base.action_manager.get_term("velocity_command")
    with torch.inference_mode():
        env.reset()
        sensor = base.scene.sensors["contact_forces"]
        sensor.data.net_forces_w_history.zero_()
        wrist = next(i for i, name in enumerate(sensor.body_names) if "wrist" in name)
        # Current root position is a sampled, valid ground endpoint. The goal
        # height convention is unchanged; only success requirements are varied.
        root = command.robot.data.root_pos_w
        command.goal_position_world[:2, :2] = root[:2, :2]
        command.goal_position_world[:2, 2] = (root[:2, 2] - command.robot.data.default_root_state[:2, 2] + .45)
        command.simple7_paid[:2] = False
        command.simple7_upper_violation[:2] = False
        command.simple7_collision_violation[:2] = False
        command.simple7_has_yaw[:2] = True
        command.simple7_goal_yaw[:2] = goal_inputs(base)["yaw"][:2] + torch.pi
        action.simple_navigation_controller.ready[:2] = False
        command.robot.data.root_lin_vel_w[:2, 0] = .4
        base.common_step_counter += 1
        base.episode_length_buf[:2] = 2
        inputs = goal_inputs(base)
        assert (inputs["measured_xy"][:2].norm(dim=1) > .1).all()
        diagnostics = _snapshot(base)
        # An intentionally conservative proxy violation without any sensor
        # force must not veto env0. Env1 additionally gets a force contact.
        for key in ("geometry_violation", "episode_geometry_violation"):
            diagnostics[key][:2] = True
        diagnostics["leg_collision"][:2] = False
        diagnostics["episode_leg_contact"][:2] = False
        sensor.data.net_forces_w_history[1, :, wrist, 0] = 10.
        base.termination_manager.compute()
        assert base.termination_manager.get_term("early_termination")[0]
        assert not base.termination_manager.get_term("avoidance_collision")[0]
        assert base.termination_manager.get_term("avoidance_collision")[1]
        assert not base.termination_manager.get_term("early_termination")[1]
        base.reward_manager.compute(dt=base.step_dt)
        terms = base.reward_manager.active_terms
        goal_reward = float(base.reward_manager._step_reward[0, terms.index("simple_success")] * base.step_dt)
        collision_reward = float(base.reward_manager._step_reward[1, terms.index("simple_collision")] * base.step_dt)
        assert abs(goal_reward - base.reward_manager.get_term_cfg("simple_success").weight) < 1e-4
        assert abs(collision_reward + base.cfg.navigation_collision_failure["penalty"]) < 1e-4
        assert base.reward_manager._step_reward[1, terms.index("simple_success")] == 0.
        statistics = base._navigation_episode_statistics
        before = dict(statistics.outcomes)
        base._reset_idx(torch.tensor([0, 1], device=base.device))
        assert statistics.outcomes["success"] == before.get("success", 0) + 1
        assert statistics.outcomes["collision"] == before.get("collision", 0) + 1
        assert not command.simple7_collision_violation[:2].any()
        assert not command.simple7_paid[:2].any()
    return dict(complete=True, method="synthetic goal/geometry/force scenarios through real Isaac managers",
                mode="collision_free_arrival", goal_radius_m=base.cfg.commands.robot_goal.at_goal_threshold,
                moving_arrival_succeeds=True, unaligned_arrival_succeeds=True,
                no_dwell_required=True, geometry_only_arrival_succeeds=True,
                simultaneous_collision_overrides_goal=True, success_reward=goal_reward,
                collision_reward=collision_reward, outcomes_match_success=True,
                reset_clears_episode_collision=True, physical_collision_trial=False,
                training_started=False)
