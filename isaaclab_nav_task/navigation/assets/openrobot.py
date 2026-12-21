# Copyright (c) 2022-2025, Fan Yang and Per Frivik, ETH Zurich.
# All rights reserved.
#
# SPDX-License-Identifier: MIT

"""Configuration for the OpenRobot wheeled quadruped."""

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets.articulation import ArticulationCfg

from . import ISAACLAB_NAV_TASKS_ASSETS_DIR

__all__ = ["OPENROBOT_CFG"]


OPENROBOT_CFG = ArticulationCfg(
    spawn=sim_utils.UrdfFileCfg(
        asset_path=f"{ISAACLAB_NAV_TASKS_ASSETS_DIR}/Robots/Openrobot/openrobot.urdf",
        fix_base=False,
        merge_fixed_joints=True,
        replace_cylinders_with_capsules=False,
        collider_type="convex_hull",
        self_collision=False,
        activate_contact_sensors=True,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=False,
            retain_accelerations=False,
            linear_damping=0.0,
            angular_damping=0.0,
            max_linear_velocity=1000.0,
            max_angular_velocity=1000.0,
            max_depenetration_velocity=1.0,
        ),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=False,
            solver_position_iteration_count=4,
            solver_velocity_iteration_count=1,
        ),
        joint_drive=sim_utils.UrdfConverterCfg.JointDriveCfg(
            gains=sim_utils.UrdfConverterCfg.JointDriveCfg.PDGainsCfg(stiffness=0.0, damping=0.0)
        ),
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, 0.26),
        joint_pos={
            ".*_JOINT1": 0.0,
            ".*_JOINT2": -0.8229227423153264,
            ".*_JOINT3": 0.0,
        },
        joint_vel={".*": 0.0},
    ),
    soft_joint_pos_limit_factor=1.0,
    actuators={
        "legs": ImplicitActuatorCfg(
            joint_names_expr=[".*_JOINT1", ".*_JOINT2"],
            effort_limit_sim=35.55,
            velocity_limit_sim=30.1,
            stiffness=25.0,
            damping=0.5,
            friction=0.0,
        ),
        "wheels": ImplicitActuatorCfg(
            joint_names_expr=[".*_JOINT3"],
            effort_limit_sim=31.2,
            velocity_limit_sim=20.83,
            stiffness=0.0,
            damping=0.5,
            friction=0.01,
        ),
    },
)
"""OpenRobot with position-controlled leg joints and velocity-controlled wheels."""
