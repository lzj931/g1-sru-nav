"""Unitree G1 specific configuration for hierarchical navigation."""

import math
import os

from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import patterns
from isaaclab.utils import configclass

import isaaclab_nav_task.navigation.mdp as mdp
from isaaclab_nav_task.navigation.assets import G1_CFG_29DOF, ISAACLAB_NAV_TASKS_ASSETS_DIR
from isaaclab_nav_task.navigation.navigation_env_cfg import (
    NavigationEnvCfg,
    RewardsCfg,
    StudentRewardsCfg,
    TeacherObservationsCfg,
)
from isaaclab_nav_task.navigation.sensors.noisy_camera import NoisyGroupedRayCasterCameraCfg
from isaaclab_nav_task.navigation.utils.noise import CropAndResizeCfg, DepthNormalizationCfg, GaussianBlurNoiseCfg


@configclass
class G1NavigationEnvCfg(NavigationEnvCfg):
    """Navigation environment with a frozen G1 WAQ-depth locomotion controller."""

    rewards: StudentRewardsCfg = StudentRewardsCfg()
    # The navigation camera has its own encoder. Sharing the frozen locomotion
    # encoder is an optional legacy experiment, not part of the default input.
    use_low_level_depth_latent: bool = False

    def __post_init__(self):
        super().__post_init__()

        from isaaclab_nav_task.navigation.mdp.observations import initialize_depth_noise_generator

        initialize_depth_noise_generator(robot_name="g1", use_jit_precompiled=False)

        self.scene.robot = G1_CFG_29DOF.replace(prim_path="{ENV_REGEX_NS}/Robot")
        self.scene.raycast_camera.prim_path = "{ENV_REGEX_NS}/Robot/torso_link"
        self.scene.raycast_camera.offset.pos = (0.0576235, 0.01753, 0.42987)
        self.scene.raycast_camera.offset.rot = (0.9149597, 0.0, 0.4035453, 0.0)
        self.scene.raycast_camera.debug_vis = False
        self.scene.height_scanner_critic.prim_path = "{ENV_REGEX_NS}/Robot/torso_link"
        self.scene.height_scanner_critic.debug_vis = False
        self.scene.g1_locomotion_depth_camera = NoisyGroupedRayCasterCameraCfg(
            prim_path="{ENV_REGEX_NS}/Robot/torso_link",
            mesh_prim_paths=["/World/ground/", "/World/envs/env_.*/Robot/(?!.*torso_link).*"],
            ray_alignment="base",
            update_period=0.1,
            offset=NoisyGroupedRayCasterCameraCfg.OffsetCfg(
                pos=(0.0576235, 0.01753, 0.42987),
                rot=(0.9149597, 0.0, 0.4035453, 0.0),
                convention="world",
            ),
            data_types=["distance_to_image_plane"],
            debug_vis=False,
            max_distance=3.0,
            min_distance=0.1,
            depth_clipping_behavior="max",
            pattern_cfg=patterns.PinholeCameraPatternCfg(
                focal_length=1.0,
                horizontal_aperture=2 * math.tan(math.radians(45.2) / 2),
                vertical_aperture=2 * math.tan(math.radians(58.06) / 2),
                width=36,
                height=48,
            ),
            aux_mesh_and_link_names={
                "torso_link_rev_1_0": None,
                "waist_yaw_link_rev_1_0": "waist_yaw_link",
                "waist_roll_link_rev_1_0": "waist_roll_link",
                "head_link": "head_link",
                "left_rubber_hand": "left_rubber_hand",
                "right_rubber_hand": "right_rubber_hand",
            },
            noise_pipeline={
                "crop_and_resize": CropAndResizeCfg(crop_region=(0, 0, 0, 0)),
                "gaussian_blur": GaussianBlurNoiseCfg(kernel_size=3, sigma=1),
                "depth_normalization": DepthNormalizationCfg(
                    depth_range=(0.2, 3.0),
                    normalize=True,
                    output_range=(-0.5, 0.5),
                ),
            },
            data_histories={"distance_to_image_plane_noised": 37},
        )
        self.commands.robot_goal.debug_vis = False

        self.actions.velocity_command = mdp.G1NavigationSE2ActionCfg(
            asset_name="robot",
            low_level_position_action=mdp.JointPositionActionCfg(
                asset_name="robot", joint_names=[".*"], scale=0.25, use_default_offset=True
            ),
            low_level_decimation=4,
            low_level_policy_file=os.path.join(
                ISAACLAB_NAV_TASKS_ASSETS_DIR,
                "Policies",
                "locomotion",
                "g1",
                # Retain the existing controller export for reproducible locomotion.
                # Its latent is consumed by NAV only when explicitly enabled below.
                "policy_action_plus_depth_latent.pt",
            ),
        )
        from .locomotion_profiles import apply_g1_loco_latent

        apply_g1_loco_latent(self, self.use_low_level_depth_latent)

        self.rewards.joint_acc_l2_joint.params = {"asset_cfg": SceneEntityCfg("robot", joint_names=[".*"])}
        # base_contact (trunk-only fall) + upper_body_contact penalty are now defined in the
        # base NavigationEnvCfg with G1 link names; no per-robot override needed here.
        self.events.randomize_action_scale.params = {
            "scale_range_x": (0.9, 1.0),
            "scale_range_y": (0.8, 1.0),
            "scale_range_theta": (0.8, 1.0),
            "scale_range_xb": 0.0,
            "scale_range_yb": 0.0,
            "scale_range_thetab": 0.0,
            "action_term": "velocity_command",
        }


@configclass
class G1NavigationEnvCfg_DEV(G1NavigationEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 1
        self.scene.terrain.terrain_generator.num_rows = 1
        self.scene.terrain.terrain_generator.num_cols = 2


@configclass
class G1NavigationEnvCfg_PLAY(G1NavigationEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 20
        self.scene.env_spacing = 2.5
        self.scene.terrain.max_init_terrain_level = None
        if self.scene.terrain.terrain_generator is not None:
            self.scene.terrain.terrain_generator.num_rows = 1
            self.scene.terrain.terrain_generator.num_cols = 10

        self.observations.policy.enable_corruption = False
        self.commands.robot_goal.debug_vis = True
        self.events.base_external_force_torque = None
        self.events.push_robot = None

        # Freeze the adaptive curricula for evaluation: the goal radius stays at
        # `commands.robot_goal.initial_goal_radius` (overridable via play.py --goal_radius)
        # instead of drifting with the loaded policy's success rate.
        self.curriculum.goal_distance = None
        self.curriculum.terrain_levels = None


@configclass
class G1NavigationTeacherEnvCfg(G1NavigationEnvCfg):
    """Privileged teacher with waypoint path and egocentric depth.

    Identical to the deployable student task except the actor also sees privileged path state
    and clean base velocity. The actor does not see the bird's-eye heightscan branch; the
    critic keeps it for asymmetric value learning.
    """

    observations: TeacherObservationsCfg = TeacherObservationsCfg()
    rewards: RewardsCfg = RewardsCfg()


@configclass
class G1NavigationTeacherEnvCfg_DEV(G1NavigationTeacherEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 1
        self.scene.terrain.terrain_generator.num_rows = 1
        self.scene.terrain.terrain_generator.num_cols = 2


@configclass
class G1NavigationTeacherEnvCfg_PLAY(G1NavigationTeacherEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 20
        self.scene.env_spacing = 2.5
        self.scene.terrain.max_init_terrain_level = None
        if self.scene.terrain.terrain_generator is not None:
            self.scene.terrain.terrain_generator.num_rows = 1
            self.scene.terrain.terrain_generator.num_cols = 10

        self.observations.policy.enable_corruption = False
        self.commands.robot_goal.debug_vis = True
        self.events.base_external_force_torque = None
        self.events.push_robot = None
        self.curriculum.goal_distance = None
        self.curriculum.terrain_levels = None


@configclass
class G1NavigationDistillEnvCfg(G1NavigationTeacherEnvCfg):
    """Teacher-observation environment used to supervise a deployable student.

    The distillation runner removes ``base_lin_vel`` and ``waypoint_path`` from this
    group's already-computed policy tensor to obtain the student input.  Reusing one
    observation group is important: computing a second copy of the delayed sensor terms
    would advance their delay buffers twice in one control step.
    """

    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 1536
        # Behavior cloning uses only the teacher actor tensor and episode metrics.  The G1
        # frozen locomotion action computes its own proprio/depth inputs, so neither of
        # these observation groups is consumed.  Removing them avoids a second depth-VAE
        # pass plus the height-scan VAE and a 5729-D critic tensor on every step.
        self.observations.critic = None
        self.observations.low_level_policy = None
        self.scene.height_scanner_critic = None


@configclass
class G1NavigationDistillEnvCfg_DEV(G1NavigationDistillEnvCfg):
    """Small deterministic-distillation task for simulator smoke tests."""

    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 1
        self.scene.terrain.terrain_generator.num_rows = 1
        self.scene.terrain.terrain_generator.num_cols = 2
