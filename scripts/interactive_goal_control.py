"""Single-robot interactive navigation state, independent of the GUI toolkit."""

from __future__ import annotations

import torch


class InteractiveGoalControl:
    """Apply candidate goals at control-step boundaries and hold physical velocity when idle."""

    def __init__(self, env, marker, policy_reset):
        self.env = env.unwrapped
        self.marker = marker
        self.policy_reset = policy_reset
        self.command = self.env.command_manager.get_term("robot_goal")
        self.action = self.env.action_manager.get_term("velocity_command")
        if not hasattr(self.command, "set_goal_world_xy") or not hasattr(self.action, "set_navigation_hold"):
            raise ValueError("Interactive goals require rough_preview and the waist locomotion controller.")
        self.running = False
        self._warmup_remaining = 0
        delay_cfg = getattr(getattr(self.env, "delay_manager", None), "cfg", None)
        target_delay = int(getattr(delay_cfg, "max_delay_target_position", 0))
        self._warmup_steps = target_delay + 1 if getattr(delay_cfg, "enabled", False) else 1
        self.action.set_navigation_hold(True)
        self.marker.set_status("Drag the goal, then click Apply Goal. Waiting.")

    def before_step(self) -> bool:
        """Return whether to run the high-level policy for this step."""
        request = self.marker.pop_request()
        if request == "stop":
            self._hold("Stopped. Drag a goal and Apply Goal to continue.")
        elif request == "apply":
            # Stop first, including on a rejected candidate. Never keep moving
            # toward an old goal after the user requested a new one.
            self.action.set_navigation_hold(True)
            self.running = False
            self._warmup_remaining = 0
            try:
                accepted = self.command.set_goal_world_xy(0, self.marker.position_world()[:2])
            except ValueError as error:
                self.marker.set_status(f"Goal rejected: {error}")
                print(f"[Interactive goal] rejected: {error}")
            else:
                self.marker.set_position(accepted)
                if self.policy_reset is not None:
                    self.policy_reset(torch.ones(self.env.num_envs, dtype=torch.bool, device=self.env.device))
                self.env.action_manager.action.zero_()
                self.env.action_manager.prev_action.zero_()
                # Flush the maximum target delay through normal held steps,
                # without advancing any sensor buffer an extra time per step.
                self._warmup_remaining = self._warmup_steps
                self.marker.set_status("Goal accepted. Updating observations...")
                print(f"[Interactive goal] accepted world XYZ: {accepted}")
        return self.running

    def after_step(self, dones: torch.Tensor) -> None:
        """Handle real episode resets and arrival after the normal observation update."""
        if bool(dones.any()):
            self.marker.set_position(tuple(self.command.goal_position_world[0].detach().cpu().tolist()))
            self._hold("Robot reset after termination. Apply Goal to start again.")
            return
        if self._warmup_remaining:
            self._warmup_remaining -= 1
            if self._warmup_remaining == 0:
                self.running = True
                self.action.set_navigation_hold(False)
                self.marker.set_status("Navigating. Drag and Apply Goal to change destination.")
        if self.running and self._at_goal():
            self._hold("Arrived. Drag and Apply Goal for the next destination.")

    def _at_goal(self) -> bool:
        root = self.command.robot.data.root_pos_w[0]
        goal = self.command.goal_position_world[0]
        if float(torch.linalg.vector_norm(root[:2] - goal[:2])) >= self.command.cfg.at_goal_threshold:
            return False
        terrain = self.env.scene.terrain
        level, column = terrain.terrain_levels[:1], terrain.terrain_types[:1]
        origin = terrain.terrain_origins[level, column]
        terrain_id = level * self.command.num_terrain_cols + column
        local_xy = root[None, :2] - origin[:, :2]
        surface_z = self.command._geodesic.surface_height(terrain_id, local_xy)[0] + origin[0, 2]
        # An XY match on a different platform must not count as arrival.
        standing_height = self.command.robot.data.default_root_state[0, 2]
        return (
            abs(float(surface_z - (goal[2] - 0.5))) <= 0.10
            and abs(float(root[2] - (surface_z + standing_height))) <= 0.25
        )

    def _hold(self, status: str) -> None:
        self.running = False
        self._warmup_remaining = 0
        self.action.set_navigation_hold(True)
        self.marker.set_status(status)

    def close(self) -> None:
        try:
            self.action.set_navigation_hold(True)
        finally:
            self.marker.close()
