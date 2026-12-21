# Copyright (c) 2022-2025, Fan Yang and Per Frivik, ETH Zurich.
# All rights reserved.
#
# SPDX-License-Identifier: MIT

"""OpenRobot-specific configuration for navigation training."""

import os

from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import patterns
from isaaclab.utils import configclass
from isaaclab.utils.noise import AdditiveUniformNoiseCfg as Unoise

import isaaclab_nav_task.navigation.mdp as mdp
from isaaclab_nav_task.navigation.assets import ISAACLAB_NAV_TASKS_ASSETS_DIR, OPENROBOT_CFG
from isaaclab_nav_task.navigation.navigation_env_cfg import NavigationEnvCfg
from isaaclab_nav_task.terrains import OPENROBOT_TERRAIN_GENERATOR_CFG


OPENROBOT_LEG_JOINT_NAMES = [
    "FL_JOINT1",
    "FL_JOINT2",
    "FR_JOINT1",
    "FR_JOINT2",
    "BL_JOINT1",
    "BL_JOINT2",
    "BR_JOINT1",
    "BR_JOINT2",
]
OPENROBOT_WHEEL_JOINT_NAMES = ["FL_JOINT3", "FR_JOINT3", "BL_JOINT3", "BR_JOINT3"]
OPENROBOT_JOINT_NAMES = OPENROBOT_LEG_JOINT_NAMES + OPENROBOT_WHEEL_JOINT_NAMES


@configclass
class OpenRobotLowLevelPolicyCfg(ObsGroup):
    """The exact 45-dimensional observation layout used to train ``policy.pt``.

    Note the absence of ``base_lin_vel``: the OpenRobot locomotion policy was trained
    without it, which is why :class:`PerceptiveNavigationSE2Action` reads the base
    velocity from the articulation instead of slicing it off this group.
    """

    base_ang_vel = ObsTerm(
        func=mdp.base_ang_vel,
        noise=Unoise(n_min=-0.2, n_max=0.2),
        clip=(-100.0, 100.0),
        scale=0.25,
    )
    projected_gravity = ObsTerm(
        func=mdp.projected_gravity,
        noise=Unoise(n_min=-0.05, n_max=0.05),
        clip=(-100.0, 100.0),
    )
    velocity_commands = ObsTerm(
        func=mdp.generated_actions,
        params={"action_name": "velocity_command"},
        clip=(-100.0, 100.0),
    )
    joint_pos = ObsTerm(
        func=mdp.joint_pos_rel_without_wheel,
        params={
            "asset_cfg": SceneEntityCfg(
                "robot", joint_names=OPENROBOT_JOINT_NAMES, preserve_order=True
            ),
            "wheel_asset_cfg": SceneEntityCfg("robot", joint_names=OPENROBOT_WHEEL_JOINT_NAMES),
        },
        noise=Unoise(n_min=-0.01, n_max=0.01),
        clip=(-100.0, 100.0),
    )
    joint_vel = ObsTerm(
        func=mdp.joint_vel_rel,
        params={
            "asset_cfg": SceneEntityCfg(
                "robot", joint_names=OPENROBOT_JOINT_NAMES, preserve_order=True
            )
        },
        noise=Unoise(n_min=-1.5, n_max=1.5),
        clip=(-100.0, 100.0),
        scale=0.05,
    )
    actions = ObsTerm(
        func=mdp.last_low_level_action,
        params={"action_term": "velocity_command"},
        clip=(-100.0, 100.0),
    )

    def __post_init__(self):
        self.enable_corruption = True
        self.concatenate_terms = True


@configclass
class OpenRobotNavigationEnvCfg(NavigationEnvCfg):
    """Navigation environment using the pre-trained OpenRobot locomotion policy."""

    def __post_init__(self):
        super().__post_init__()

        from isaaclab_nav_task.navigation.mdp.depth_utils.camera_config import get_camera_config
        from isaaclab_nav_task.navigation.mdp.observations import initialize_depth_noise_generator

        initialize_depth_noise_generator(robot_name="openrobot", use_jit_precompiled=False)
        get_camera_config("openrobot")

        self.scene.robot = OPENROBOT_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
        self.scene.raycast_camera.prim_path = "{ENV_REGEX_NS}/Robot/base_link"
        self.scene.raycast_camera.offset.pos = (0.3, 0.0, 0.15)
        self.scene.raycast_camera.offset.rot = (0.9848078, 0.0, 0.1736482, 0.0)  # 20 degrees down
        # OpenRobot's depth VAE was trained on this ZED intrinsic (HFOV ~106deg, VFOV ~79deg)
        # over a 0.25-11 m range, not on the base config's 87x58 deg / 3 m ZedX setup that
        # matches G1. Both produce a 64x40 image, so only the geometry and range differ --
        # keeping the base values would feed the encoder out-of-distribution depth.
        self.scene.raycast_camera.max_distance = 11.0
        self.scene.raycast_camera.depth_clipping_behavior = "none"
        # Exact aperture-form equivalent of the ZED camera_info intrinsics this task used
        # upstream, `from_ros_camera_info(fx=fy=72.7025, cx=94.4457, cy=62.5424, 192x120,
        # downsample_factor=3)`. That constructor was a monkey patch in the wheel_car repo's
        # terrains/patches.py, which is not ported here, so the conversion is inlined:
        #   downsampled 64x40 intrinsics -> fx = fy = 24.2342, cx = 31.4819, cy = 20.8475
        #   horizontal/vertical_aperture = W/fx, H/fy       (focal_length = 1.0)
        #   aperture_offset              = (c - size/2) * aperture / size
        # Round-trips exactly through RayCasterCamera's intrinsic-matrix formula.
        self.scene.raycast_camera.pattern_cfg = patterns.PinholeCameraPatternCfg(
            focal_length=1.0,
            horizontal_aperture=2.6408995564114024,  # HFOV ~105.73 deg
            vertical_aperture=1.6505622227571266,  # VFOV ~79.06 deg
            horizontal_aperture_offset=-0.021378907190261698,
            vertical_aperture_offset=0.03496991162614761,
            width=64,
            height=40,
        )
        self.scene.height_scanner_critic.prim_path = "{ENV_REGEX_NS}/Robot/base_link"

        # Wheel-legal terrain. Assigned wholesale rather than mutated in place: `configclass`
        # deep-copies every cfg instance, so this leaves the G1 task and the module-level
        # TERRAIN_GENERATOR_CFG completely untouched.
        self.scene.terrain.terrain_generator = OPENROBOT_TERRAIN_GENERATOR_CFG

        self.observations.low_level_policy = OpenRobotLowLevelPolicyCfg()
        # Feed the high-level actor and critic the command that was actually
        # executed after filtering and mode projection, not the raw Gaussian
        # sample that may contain mutually exclusive components.
        self.observations.policy.last_action = ObsTerm(
            func=mdp.generated_actions,
            params={"action_name": "velocity_command"},
        )
        self.observations.critic.last_action = ObsTerm(
            func=mdp.generated_actions,
            params={"action_name": "velocity_command"},
        )

        self.actions.velocity_command = mdp.PerceptiveNavigationSE2ActionCfg(
            asset_name="robot",
            low_level_position_action=mdp.JointPositionActionCfg(
                asset_name="robot",
                joint_names=OPENROBOT_LEG_JOINT_NAMES,
                scale={".*_JOINT1": 0.5, ".*_JOINT2": 0.27},
                use_default_offset=True,
                preserve_order=True,
            ),
            low_level_velocity_action=mdp.JointVelocityActionCfg(
                asset_name="robot",
                joint_names=OPENROBOT_WHEEL_JOINT_NAMES,
                scale=5.0,
                use_default_offset=True,
                preserve_order=True,
            ),
            low_level_decimation=4,
            low_level_policy_file=os.path.join(
                ISAACLAB_NAV_TASKS_ASSETS_DIR,
                "Policies",
                "locomotion",
                "openrobot",
                "policy.pt",
            ),
            low_level_action_clip=4.0,
            low_level_command_clip=1.0,
            enforce_vx_exclusive_mode=False,
            force_zero_vy=True,
            stop_at_goal=True,
            goal_command_name="robot_goal",
            goal_distance_threshold=0.5,
            observation_group="low_level_policy",
            policy_scaling=[1.0, 1.0, 1.0],
            use_raw_actions=True,
            policy_distr_type="gaussian",
        )

        self.rewards.joint_acc_l2_joint.params = {
            "asset_cfg": SceneEntityCfg("robot", joint_names=OPENROBOT_JOINT_NAMES, preserve_order=True)
        }
        # The base config's soft arm-brush penalty matches G1 link names
        # (shoulder/elbow/wrist). OpenRobot is a wheeled quadruped with no such
        # bodies, and its leg links already terminate the episode via
        # `base_contact` below, so the soft penalty is dropped rather than remapped.
        self.rewards.upper_body_contact = None
        self.terminations.base_contact.params = {
            "sensor_cfg": SceneEntityCfg(
                "contact_forces", body_names=["base_link", ".*_LINK1", ".*_LINK2"]
            ),
            "threshold": 1.0,
        }

        self.events.randomize_low_pass_filter_alpha.params = {
            "alpha_range": (0.1, 0.6),
            "action_term": "velocity_command",
            "per_dimension": True,
            "alpha_range_vx": (0.1, 0.6),
            "alpha_range_vy": (0.1, 0.6),
            "alpha_range_omega": (0.1, 0.6),
        }


@configclass
class OpenRobotNavigationEnvCfg_DEV(OpenRobotNavigationEnvCfg):
    """Reduced scene for development and smoke tests."""

    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 1
        self.scene.terrain.terrain_generator.num_rows = 1
        self.scene.terrain.terrain_generator.num_cols = 2


@configclass
class OpenRobotNavigationEnvCfg_PLAY(OpenRobotNavigationEnvCfg):
    """Small deterministic scene for visual policy evaluation."""

    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 20
        self.scene.env_spacing = 2.5
        self.scene.terrain.max_init_terrain_level = None
        if self.scene.terrain.terrain_generator is not None:
            self.scene.terrain.terrain_generator.num_rows = 1
            self.scene.terrain.terrain_generator.num_cols = 10

        self.observations.policy.enable_corruption = False
        self.observations.low_level_policy.enable_corruption = False
        self.commands.robot_goal.debug_vis = True
        self.events.push_robot = None

        # Freeze the adaptive curricula for evaluation so the goal radius stays at
        # `commands.robot_goal.initial_goal_radius` instead of drifting with the
        # loaded policy's success rate.
        self.curriculum.goal_distance = None
        self.curriculum.terrain_levels = None
