"""CPU checks for navigation progress milestones and asynchronous goal resets."""
import importlib
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace as NS
import unittest
from unittest.mock import patch

import torch


class RoomCommand:
    def _resample_command(self, ids):
        pass  # Tests supply the sampled goal distance directly.


package = ModuleType("stall_fixture")
package.__path__ = [str(Path(__file__).resolve().parents[1] / "isaaclab_nav_task/navigation/mdp/navigation")]
with patch.dict(sys.modules, {package.__name__: package,
                             "stall_fixture.room_commands": NS(RoomNavigationGoalCommand=RoomCommand)}):
    rewards = importlib.import_module("stall_fixture.simple_navigation_rewards")


class StallCostTests(unittest.TestCase):
    def setUp(self):
        n = 5
        self.command = command = rewards.SimpleNavigationGoalCommand()
        command.num_envs, command.device, command.cfg = n, "cpu", NS()
        command.geo_distance_to_goal = torch.full((n,), 20.0)
        self.env = command.env = NS(
            step_dt=0.2, common_step_counter=1000,
            command_manager=NS(get_term=lambda name: command),
            termination_manager=NS(dones=torch.zeros(n, dtype=torch.bool)),
        )
        command._resample_command(slice(None))
        self.state = {key: torch.zeros(n, dtype=torch.bool) for key in ("collision", "reached", "terminal")}
        snapshot = patch.object(rewards, "snapshot", return_value=self.state)
        snapshot.start()
        self.addCleanup(snapshot.stop)

    def test_grace_ramp_and_saturation_use_simulated_seconds(self):
        for dt in (0.2, 0.1):
            self.env.step_dt = dt
            for seconds, expected in ((0, 0.), (3, 0.), (4, .5), (5, 1.), (10, 1.)):
                self.env.common_step_counter = 1000 + round(seconds / dt)
                cost = rewards.stall_cost(self.env)
                torch.testing.assert_close(cost, torch.full_like(cost, expected))
                torch.testing.assert_close(rewards.stall_cost(self.env), cost)

    def test_reversing_and_replanning_do_not_refresh_the_clock(self):
        self.env.common_step_counter += 20
        self.command.simple7_previous_geo.fill_(19.9)
        self.assertEqual(rewards.stall_cost(self.env)[0], .5)
        self.env.common_step_counter += 5
        self.command.simple7_previous_geo.fill_(19.85)
        self.assertEqual(rewards.stall_cost(self.env)[0], 0.)
        self.env.common_step_counter += 15
        self.command.simple7_previous_geo.fill_(21.0)
        self.command.path_progress = torch.zeros(5)
        self.assertEqual(rewards.stall_cost(self.env)[0], 0.)
        self.env.common_step_counter += 10
        self.command.simple7_previous_geo.fill_(19.8)
        self.assertEqual(rewards.stall_cost(self.env)[0], 1.)

    def test_partial_reset_reseeds_only_the_new_goal(self):
        self.env.common_step_counter += 100
        self.command.geo_distance_to_goal[0] = 25.
        self.command._resample_command([0])
        torch.testing.assert_close(rewards.stall_cost(self.env), torch.tensor([0., 1., 1., 1., 1.]))
        self.env.common_step_counter += 30
        self.command.simple7_previous_geo[0] = 24.8
        torch.testing.assert_close(rewards.stall_cost(self.env), torch.tensor([0., 1., 1., 1., 1.]))

    def test_terminal_events_and_controller_takeover_are_exempt(self):
        self.env.common_step_counter += 50
        for index, mask in enumerate(self.state.values()):
            mask[index] = True
        self.env.termination_manager.dones[3] = True  # Includes timeouts.
        torch.testing.assert_close(rewards.stall_cost(self.env), torch.tensor([0., 0., 0., 0., 1.]))
