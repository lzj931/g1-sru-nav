"""Behavior checks for shared train/deploy control and the navigation rewards."""
import ast
import importlib.util
import math
from pathlib import Path
import sys
import types
import unittest
from unittest.mock import patch
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
MDP = ROOT / "isaaclab_nav_task/navigation/mdp/navigation"


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


contract = load(MDP / "navigation_contract.py", "simple7_contract_test")
package = types.ModuleType("simple7_fixture"); package.__path__ = [str(MDP)]
sys.modules[package.__name__] = package
sys.modules["simple7_fixture.navigation_contract"] = contract
commands = types.ModuleType("simple7_fixture.room_commands")
commands.RoomNavigationGoalCommand = object
sys.modules[commands.__name__] = commands
v2 = types.ModuleType("simple7_fixture.room_low_obstacle_rewards_v2")
v2._snapshot = lambda env: env.diagnostics
sys.modules[v2.__name__] = v2
avoidance = types.ModuleType("simple7_fixture.room_avoidance")
avoidance._boundary_snapshot = lambda env: env.boundary
avoidance._record_goal_result = lambda *a, **kw: None
sys.modules[avoidance.__name__] = avoidance
rewards = load(MDP / "simple_navigation_rewards.py", "simple7_fixture.simple_navigation_rewards")
NS = types.SimpleNamespace


def control_args(n=1, distance=1., yaw=0., goal_yaw=0., has_yaw=False):
    return dict(distance=np.full(n, distance, np.float32), yaw=np.full(n, yaw, np.float32),
                goal_yaw=np.full(n, goal_yaw, np.float32), has_yaw=np.full(n, has_yaw),
                measured_xy=np.zeros((n, 2), np.float32), measured_wz=np.zeros(n, np.float32),
                height_ok=np.ones(n, bool), dt=.2)


def make_env(n=2):
    z = lambda: torch.zeros(n)
    b = lambda: torch.zeros(n, dtype=torch.bool)
    root = torch.tensor([[0., 0., .85]]).repeat(n, 1)
    default = torch.zeros((n, 13)); default[:, 2] = .8
    data = NS(root_pos_w=root, root_quat_w=torch.tensor([[1., 0., 0., 0.]]).repeat(n, 1),
              root_lin_vel_b=torch.zeros((n, 3)), root_lin_vel_w=torch.zeros((n, 3)),
              root_ang_vel_b=torch.zeros((n, 3)), default_root_state=default)
    robot = NS(data=data)
    command = NS(robot=robot, cfg=NS(room_goal_height_tolerance=.25),
        goal_position_world=torch.tensor([[1., 0., .5]]).repeat(n, 1),
        simple7_goal_yaw=z(), simple7_has_yaw=b(), simple7_previous_geo=torch.full((n,), 2.),
        simple7_paid=b(), simple7_upper_violation=b(), geo_field=torch.zeros(n, 1, 1))
    command._geodesic = NS(sample_distance=lambda field, xy: torch.full((n,), 1.8))
    controller = contract.NavigationContract(n, backend="torch")
    action = NS(simple_navigation_controller=controller, processed_actions=torch.zeros((n, 3)),
                simple_previous_command=torch.zeros((n, 3)))
    terrain = NS(terrain_origins=torch.zeros((1, n, 3)), terrain_levels=torch.zeros(n, dtype=torch.long),
                 terrain_types=torch.arange(n))
    sensor = NS(body_names=["left_wrist_yaw_link"], data=NS(net_forces_w_history=torch.zeros((n, 1, 1, 3))))
    class Scene:
        def __getitem__(self, key): return robot if key == "robot" else self.sensors[key]
    scene = Scene();scene.terrain=terrain;scene.sensors={"contact_forces":sensor}
    env = NS(num_envs=n, device="cpu", step_dt=.2, common_step_counter=1, scene=scene,
             command_manager=NS(get_term=lambda name:command), action_manager=NS(get_term=lambda name:action),
             termination_manager=NS(terminated=b(), get_term=lambda name: b()),
             diagnostics=dict(geometry_violation=b(), leg_collision=b(), episode_geometry_violation=b(),
                              episode_leg_contact=b(), geometry_clearance_cost=z(), geometry_intrusion_cost=z()),
             boundary=dict(nonfloor_violation=b(), episode_nonfloor_violation=b()))
    return env, command, action


class ContractTests(unittest.TestCase):
    def test_radial_cap_preserves_direction_after_filter(self):
        c = contract.NavigationContract(2)
        nominal = np.array([[3., .5, 4.], [.8, .5, -4.]], np.float32)
        out = c.update(nominal, np.zeros((2, 3), np.float32), np.zeros((2, 3), np.float32), **control_args(2))
        self.assertTrue(np.all(np.linalg.norm(out[:, :2], axis=1) <= .800001))
        self.assertAlmostEqual(out[1, 1]/out[1, 0], .5/.8, places=6)
        self.assertTrue(np.all(abs(out[:, 2]) <= 1.57))

    def test_brake_before_turn_and_turn_continues_while_rotating(self):
        c = contract.NavigationContract(1)
        args = control_args(distance=.2, goal_yaw=1.2, has_yaw=True)
        args["measured_xy"][:] = [.3, 0.]
        previous = np.array([[.6, 0., 0.]], np.float32)
        out = c.update(np.ones((1, 3), np.float32), previous, np.full((1, 3), .5, np.float32), **args)
        self.assertAlmostEqual(out[0, 0], .3);self.assertEqual(out[0, 2], 0.)
        args["measured_xy"][:] = 0.; args["measured_wz"][:] = .4
        out = c.update(np.ones((1, 3), np.float32), np.zeros((1, 3), np.float32), np.zeros((1, 3), np.float32), **args)
        self.assertAlmostEqual(out[0, 2], .6, places=5);self.assertFalse(c.ready[0])

    def test_no_yaw_settle_and_zero_yaw_are_distinct(self):
        for has_yaw, yaw, expected in ((False, 1.2, True), (True, 1.2, False), (True, 0., True)):
            c = contract.NavigationContract(1)
            args = control_args(distance=.2, yaw=yaw, has_yaw=has_yaw)
            for _ in range(3):
                c.update(np.ones((1, 3), np.float32), np.zeros((1, 3), np.float32), np.zeros((1, 3), np.float32), **args)
            self.assertEqual(bool(c.ready[0]), expected)
        self.assertIsNone(contract.optional_yaw_from_xyzw([0, 0, 0, 0]))
        self.assertEqual(contract.optional_yaw_from_xyzw([0, 0, 0, 1]), 0.)

    def test_stop_reset_subset_height_and_exit(self):
        c = contract.NavigationContract(2)
        args = control_args(2, distance=.2)
        for _ in range(3):c.update(np.zeros((2, 3), np.float32), np.zeros((2, 3), np.float32), np.zeros((2, 3), np.float32), **args)
        self.assertTrue(c.ready.all());c.reset(np.array([0]));self.assertFalse(c.ready[0]);self.assertTrue(c.ready[1])
        args["distance"][:] = .4
        out = c.update(np.ones((2, 3), np.float32), np.zeros((2, 3), np.float32), np.zeros((2, 3), np.float32), stop=np.array([True, False]), **args)
        self.assertTrue((out[0] == 0).all());self.assertFalse(c.ready.any())
        args["distance"][:] = .2;args["height_ok"][:] = False
        c.update(np.zeros((2, 3), np.float32), np.zeros((2, 3), np.float32), np.zeros((2, 3), np.float32), **args)
        self.assertFalse(c.active.any())

    def test_torch_numpy_sequence_parity_and_angle_wrap(self):
        rng=np.random.default_rng(60);n=8
        a=contract.NavigationContract(n);b=contract.NavigationContract(n,backend="torch")
        for i in range(60):
            nominal=rng.normal(size=(n,3)).astype(np.float32)
            previous=rng.normal(size=(n,3)).astype(np.float32)
            alpha=rng.uniform(.4,.9,(n,3)).astype(np.float32)
            args=control_args(n,distance=.2 if i%3 else 1.,yaw=math.pi-.02,goal_yaw=-math.pi+.02,has_yaw=i%2==0)
            out=a.update(nominal,previous,alpha,**args)
            ts={k:torch.from_numpy(v) if isinstance(v,np.ndarray) else v for k,v in args.items()}
            other=b.update(torch.from_numpy(nominal),torch.from_numpy(previous),torch.from_numpy(alpha),**ts).numpy()
            np.testing.assert_allclose(out,other,atol=2e-7)
            np.testing.assert_array_equal(a.ready,b.ready.numpy())

    def test_reject_invalid_inputs(self):
        with self.assertRaises(ValueError):contract.NavigationContractConfig(planar_speed_limit=-.8)
        c=contract.NavigationContract(1);args=control_args()
        with self.assertRaises(ValueError):c.update(np.array([[np.nan,0,0]],np.float32),np.zeros((1,3),np.float32),np.zeros((1,3),np.float32),**args)


class RewardTests(unittest.TestCase):
    def test_progress_is_current_interval_and_heading_bounded(self):
        e,c,a=make_env()
        distance=rewards.distance_progress(e)*e.step_dt
        heading=.2*rewards.heading_progress(e)*e.step_dt
        torch.testing.assert_close(distance,torch.full((2,),.2))
        self.assertTrue(bool((heading.abs()<=.2*distance+1e-7).all()))
        self.assertTrue(torch.equal(rewards.distance_progress(e)*e.step_dt,distance))
        e.common_step_counter+=1;c._geodesic.sample_distance=lambda field,xy:torch.full((2,),2.)
        self.assertTrue(bool((rewards.distance_progress(e)<0).all()))

    def test_unsafe_positive_progress_blocked_and_negative_retained(self):
        e,c,a=make_env();e.diagnostics['geometry_violation'][:]=True
        self.assertTrue(bool((rewards.distance_progress(e)==0).all()))
        e.common_step_counter+=1;c._geodesic.sample_distance=lambda field,xy:torch.full((2,),2.)
        self.assertTrue(bool((rewards.distance_progress(e)<0).all()))

    def test_safety_uses_max_not_stacked_penalties(self):
        e,c,a=make_env();e.diagnostics['geometry_clearance_cost'][:]=1;e.diagnostics['geometry_intrusion_cost'][:]=1
        e.diagnostics['leg_collision'][:]=True
        torch.testing.assert_close(rewards.safety_cost(e)*e.step_dt,torch.full((2,),1.2))
        e.termination_manager.terminated[:]=True
        torch.testing.assert_close(rewards.safety_cost(e)*e.step_dt,torch.full((2,),20.))
        # Severe-drop costs moved to the separate fall term before this change.
        e.termination_manager.get_term=lambda name: torch.ones(2,dtype=torch.bool) if name=='drop_termination' else torch.zeros(2,dtype=torch.bool)
        torch.testing.assert_close(rewards.fall_cost(e)*e.step_dt,torch.full((2,),2.))

    def test_one_success_bonus_no_ratio_and_failure_wins(self):
        e,c,a=make_env();c.goal_position_world[:,:2]=.1;a.simple_navigation_controller.ready[:]=True
        torch.testing.assert_close(60*rewards.success_bonus(e)*e.step_dt,torch.full((2,),60.))
        e.common_step_counter+=1
        self.assertTrue(bool((rewards.success_bonus(e)==0).all()))
        e,c,a=make_env();c.goal_position_world[:,:2]=.1;a.simple_navigation_controller.ready[:]=True
        e.termination_manager.terminated[:]=True
        self.assertFalse(bool(rewards.goal_reached(e).any()))

    def test_nonforward_penalizes_lateral_motion_in_clear_space_and_near_obstacles(self):
        e,c,a=make_env();e.scene['robot'].data.root_lin_vel_b[:,:2]=torch.tensor([[.5,.2],[.1,.5]])
        value=rewards.nonforward_cost(e)
        self.assertGreater(float(value[0]),0.);self.assertGreater(float(value[1]),float(value[0]))
        e,c,a=make_env();e.diagnostics["front_clearance_m"] = torch.full((2,), .4)
        e.scene['robot'].data.root_lin_vel_b[:,:2]=torch.tensor([[.1,.5],[.1,.5]])
        self.assertTrue(bool((rewards.nonforward_cost(e)>0).all()))
        e.common_step_counter+=1;c.goal_position_world[:,:2]=.1
        self.assertTrue(bool((rewards.nonforward_cost(e)==0).all()))

    def test_smoothness_measures_final_si_command_and_time_scale(self):
        e,c,a=make_env();a.processed_actions[:,0]=.4
        torch.testing.assert_close(-.004*rewards.command_smoothness(e)*e.step_dt,torch.full((2,),-.002))
        torch.testing.assert_close(-.1*rewards.time_cost(e)*e.step_dt,torch.full((2,),-.02))
        e.common_step_counter+=1;c.goal_position_world[:,:2]=.1
        self.assertTrue(bool((rewards.command_smoothness(e)==0).all()))

    def test_near_obstacle_cost_has_a_smooth_warning_band(self):
        e, _, _ = make_env()
        e.diagnostics["minimum_clearance_m"] = torch.tensor([.30, .10])
        value = rewards.near_obstacle_cost(e)
        torch.testing.assert_close(value, torch.tensor([0.0, 0.5625]))

    def test_front_obstacle_brake_cost_is_zero_clear_and_positive_close(self):
        e, _, _ = make_env(6)
        e.diagnostics["front_clearance_m"] = torch.tensor([1.60, 1.50, 1.40, 1.40, .35, .50])
        e.scene["robot"].data.root_lin_vel_b[:, 0] = torch.tensor([.8, .8, .8, .5, .8, .8])
        value = rewards.front_obstacle_brake_cost(e)
        torch.testing.assert_close(value[[0, 1, 3]], torch.zeros(3))
        self.assertGreater(float(value[2]), 0.0)
        self.assertAlmostEqual(float(value[4]), (.8 - .05) ** 2)
        # The reward's configured distances must also work with a cached snapshot.
        overridden = rewards.front_obstacle_brake_cost(e, warning_distance=1.0, stop_distance=.5)
        self.assertEqual(float(overridden[2]), 0.0)
        self.assertAlmostEqual(float(overridden[5]), (.8 - .05) ** 2)
        self.assertLess(float(value[5]), float(overridden[5]))

    def test_upper_contact_warning_combines_clearance_closing_and_force(self):
        e, _, _ = make_env(6)
        e.cfg = NS(navigation_collision_failure={"enabled": True})
        e.boundary["outside_bounds"] = torch.zeros(6, dtype=torch.bool)
        e.diagnostics["arm_clearance_all_m"] = torch.tensor([.35, .20, .20, .20, .05, float("inf")])
        e.diagnostics["previous_arm_clearance_m"] = torch.tensor([.50, .20, .28, .28, .35, float("inf")])
        sensor_force = e.scene.sensors["contact_forces"].data.net_forces_w_history
        sensor_force[3, :, 0, 0] = .575  # halfway from warning to terminal force
        sensor_force[4, :, 0, 0] = 1.1   # terminal collision suppresses the shaping term
        value = rewards.upper_contact_warning_cost(e)
        torch.testing.assert_close(value, torch.tensor([0., .075625, .106875, .156875, 0., 0.]))
        torch.testing.assert_close(rewards.collision_cost(e) * e.step_dt,
                                   torch.tensor([0., 0., 0., 0., 1., 0.]))

    def test_arm_ttc_only_charges_forward_motion_during_imminent_approach(self):
        e, _, _ = make_env(9)
        e.cfg = NS(navigation_collision_failure={"enabled": True})
        e.boundary["outside_bounds"] = torch.zeros(9, dtype=torch.bool)
        e.diagnostics["arm_clearance_all_m"] = torch.tensor([.1, .1, .1, .1, .1, .1, .31, .1, .1])
        e.diagnostics["previous_arm_clearance_m"] = torch.tensor([
            .2, .2, .2, .1, .05, .14, .6, float("inf"), .2])
        e.scene["robot"].data.root_lin_vel_b[:, 0] = torch.tensor([.8, .4, -.1, .8, .8, .8, .8, .8, .8])
        e.scene.sensors["contact_forces"].data.net_forces_w_history[-1, :, 0, 0] = 1.1
        torch.testing.assert_close(rewards.arm_ttc_cost(e), torch.tensor([.25, .0625] + [0.] * 7))

    def test_sweep_closing_cost_catches_moving_opposite_hand_at_zero_vx(self):
        e, _, _ = make_env(6)
        e.cfg = NS(arm_sweep_enabled=True, navigation_collision_failure={'enabled': True})
        e.boundary['outside_bounds'] = torch.zeros(6, dtype=torch.bool)
        e.diagnostics['arm_segment_clearance_m'] = torch.tensor([[.05, .25]] * 6)
        e.diagnostics['previous_arm_segment_clearance_m'] = torch.tensor(
            [[.05, v] for v in [.45, .32, .25, .16, float('inf'), .45]])
        e.scene.sensors['contact_forces'].data.net_forces_w_history[-1, :, 0, 0] = 1.1
        cost = rewards.arm_ttc_cost(e)
        self.assertTrue(0 < cost[1] < cost[0] <= 1.)
        torch.testing.assert_close(cost[2:], torch.zeros(4))

    def test_profile_has_eleven_base_weights_and_separate_collision_profile(self):
        tree=ast.parse((ROOT/'isaaclab_nav_task/navigation/config/g1/simple_navigation_profile.py').read_text())
        weights=next(ast.literal_eval(x.value) for x in tree.body if isinstance(x,ast.Assign)
                     and any(isinstance(t,ast.Name) and t.id=='REWARD_WEIGHTS' for t in x.targets))
        self.assertEqual(len(weights),11);self.assertEqual(weights['simple_success'],400.)
        self.assertEqual(weights['simple_heading'],.3)
        self.assertEqual(weights['simple_front_obstacle_brake'],-8.)


if __name__=='__main__':unittest.main(verbosity=2)
