"""CPU checks for guided contact capture and episode-bounded labels."""

import unittest

import torch

from test_simple_navigation import NS, ROOT, load, make_env, rewards

future_contact_targets = load(ROOT / "scripts/guided_targets.py", "guided_target_fixture").future_contact_targets


class ContactCaptureTests(unittest.TestCase):
    def test_snapshot_preserves_simultaneous_contacts_through_reset(self):
        env, command, _ = make_env(5)
        command.path_progress = torch.zeros(5)
        command._interpolate_path_points = lambda s: torch.stack((s, 0*s), -1)
        env.cfg = NS(navigation_collision_failure={"enabled": True},
                     navigation_guided={"enabled": True, "heading_lookahead_m": 1.0})
        sensor = env.scene.sensors["contact_forces"]
        sensor.body_names = ["right_elbow_link", "left_ankle_roll_link", "left_wrist_yaw_link", "left_shoulder_pitch_link"]
        forces = sensor.data.net_forces_w_history = torch.zeros(5, 2, 4, 3)
        forces[0, 0, 0, :2] = .8  # norm exceeds 1 N even though neither component does
        forces[0, 1, 2, 0] = 2.
        forces[1, 1, 3, 0] = 1.1
        forces[2, 1, 0, 0] = 1.1
        forces[4, 1, 2, 0] = 1.  # exactly 1 N and normal foot support are not arm collisions
        forces[4, 1, 1, 2] = 500.
        env.diagnostics["leg_collision"][[0, 3]] = True
        base = torch.tensor([True, False, True, False, False])
        env.termination_manager.get_term = {"base_contact": base}.__getitem__
        state = rewards.snapshot(env)
        step, labels = env._guided_contacts
        self.assertEqual(step, env.common_step_counter)
        torch.testing.assert_close(labels.any(-1), state["collision"])
        forces.zero_()
        base.zero_()
        env.diagnostics["leg_collision"].zero_()
        expected = torch.tensor([[1, 1, 1, 1], [1, 0, 0, 0], [0, 1, 0, 1],
                                 [0, 0, 1, 0], [0, 0, 0, 0]], dtype=torch.bool)
        torch.testing.assert_close(labels, expected)
        env.common_step_counter += 1
        rewards.snapshot(env)
        self.assertFalse(env._guided_contacts[1].any())

    def test_disabled_does_not_collect_labels(self):
        env, _, _ = make_env()
        env.cfg = NS(navigation_guided={"enabled": False})
        rewards.snapshot(env)
        self.assertFalse(hasattr(env, "_guided_contacts"))

    def test_heading_uses_route_instead_of_goal_when_detouring(self):
        env, command, _ = make_env()
        env.cfg = NS(navigation_guided={"enabled": True, "heading_lookahead_m": 1.0})
        command.path_progress = torch.zeros(2)
        command._interpolate_path_points = lambda s: torch.stack((0*s, s), -1)
        # Facing the goal, but the first metre of the route goes to the left.
        torch.testing.assert_close(rewards.heading_progress(env), torch.zeros(2), atol=1e-6, rtol=0)


class ContactTargetsTests(unittest.TestCase):
    def test_horizons_include_current_transition_and_stop_at_each_reset(self):
        contacts = torch.zeros(7, 2, 4, dtype=torch.bool)
        dones = torch.zeros(7, 2, dtype=torch.bool)
        contacts[5, 0, [0, 2]] = True
        contacts[6, 0, 1] = True
        dones[5:, 0] = True
        dones[1:3, 1] = True  # one safe ending immediately followed by a collision
        contacts[2, 1, 3] = True
        targets, valid = future_contact_targets(contacts, dones)
        self.assertEqual(targets.shape, (7, 2, 12))
        self.assertEqual(valid.shape, targets.shape)
        self.assertEqual(valid.dtype, torch.bool)
        self.assertEqual(targets.dtype, torch.float32)
        self.assertTrue(valid[:, 0].all())
        hit = [1., 0., 1., 0.]
        for row, expected in enumerate(([0.] * 8 + hit, [0.] * 4 + hit * 2, hit * 3)):
            self.assertEqual(targets[2 * row, 0].tolist(), expected)
            self.assertEqual(targets[2 * row + 1, 0].tolist(), expected)
        self.assertEqual(targets[6, 0].tolist(), [0., 1., 0., 0.] * 3)
        self.assertTrue(valid[:3, 1].all())
        self.assertFalse(targets[:2, 1].any())
        self.assertEqual(targets[2, 1].tolist(), [0., 0., 0., 1.] * 3)

    def test_live_rollout_tail_is_censored_per_horizon(self):
        contacts = torch.zeros(6, 1, 4, dtype=torch.bool)
        dones = torch.zeros(6, 1, dtype=torch.bool)
        targets, valid = future_contact_targets(contacts, dones)
        self.assertFalse(targets.any())
        self.assertEqual(valid[:, 0].sum(-1).tolist(), [12, 8, 8, 4, 4, 0])
        self.assertEqual(valid[1, 0].tolist(), [True] * 8 + [False] * 4)


if __name__ == "__main__":
    unittest.main()
