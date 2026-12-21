"""Actor inputs for path-guided dual-camera navigation."""

import torch


def guided_body_velocity(env) -> torch.Tensor:
    """Planar measured velocity in the body frame, in m/s. Noise is applied by the manager."""
    velocity = env.scene["robot"].data.root_lin_vel_b
    return env.delay_manager.compute_delayed_lin_vel(velocity)[:, :2]


def previous_processed_command(env) -> torch.Tensor:
    """Command used during the just-completed step, after clipping/filtering, in m/s and rad/s."""
    return env.action_manager.get_term("velocity_command").processed_actions


def camera_ages_s(env) -> torch.Tensor:
    """Effective simulated observation delay in seconds, ordered head then waist.

    This term precedes the depth term, which appends one new frame. On reset the
    oldest available frame is therefore only as old as the number of prior pushes.
    Reading history length avoids advancing either camera's delay buffer twice.
    """
    manager = env.delay_manager
    if not manager.enabled:
        return torch.zeros((env.num_envs, 2), device=env.device)
    ages = []
    for name in ("raycast_camera", "waist_depth_camera"):
        state = manager.get_or_create_depth_delay_buffer(name)
        # Isaac Lab's DelayBuffer exposes the per-environment fill level on its circular buffer.
        history = state.buffer._circular_buffer.current_length
        ages.append(torch.minimum(state.time_lags, history))
    return torch.stack(ages, dim=-1).float() * env.step_dt


def guided_path(env) -> torch.Tensor:
    """Five body-frame XY waypoints, unit tangent, cross-track distance and corridor bit."""
    return env.command_manager.get_term("robot_goal").waypoint_observation(
        num_waypoints=5, spacing=1.0, distance_scale=10.0, include_progress=False
    )
