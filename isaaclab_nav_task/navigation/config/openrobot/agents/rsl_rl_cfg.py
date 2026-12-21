# Copyright (c) 2022-2025, Fan Yang and Per Frivik, ETH Zurich.
# All rights reserved.
#
# SPDX-License-Identifier: MIT

"""RSL-RL agent configurations for OpenRobot navigation tasks."""

from isaaclab.utils import configclass

from isaaclab_nav_task.navigation.config.rl_cfg import (
    RslRlOnPolicyRunnerCfg,
    RslRlPpoActorCriticCfg,
    RslRlPpoAlgorithmCfg,
)


@configclass
class OpenRobotNavPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    """PPO runner configuration for OpenRobot high-level navigation."""

    num_steps_per_env = 16
    max_iterations = 15000
    save_interval = 500
    logger = "tensorboard"
    seed = 70
    wandb_project = "isaaclab_nav_openrobot"
    experiment_name = "openrobot_navigation_ppo"
    class_name = "OnPolicyRunner"
    obs_groups = {"policy": ["policy"], "critic": ["critic"]}
    clip_actions = None
    empirical_normalization = None
    reward_shifting_value = 0.05
    policy = RslRlPpoActorCriticCfg(
        class_name="ActorCriticSRU",
        init_noise_std=1.0,
        noise_std_type="log",
        state_dependent_std=False,
        actor_obs_normalization=False,
        critic_obs_normalization=False,
        actor_hidden_dims=[512, 256, 128],
        critic_hidden_dims=[512, 256, 128],
        activation="elu",
        rnn_hidden_dim=512,
        rnn_type="lstm_sru",
        rnn_num_layers=1,
        dropout=0.2,
        num_cameras=1,
        image_input_dims=(64, 5, 8),
        height_input_dims=(64, 7, 7),
        random_hidden_state_reset=False,
    )
    algorithm = RslRlPpoAlgorithmCfg(
        class_name="PPO",
        # 0.01 under RSL-RL 3.1 is the same effective scale as the 0.02 this task
        # used pre-3.1, whose loss/schedule changes doubled the value-loss weight.
        value_loss_coef=0.01,
        use_clipped_value_loss=True,
        clip_param=0.2,
        value_clip_param=0.2,
        entropy_coef=0.00375,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        # Cap the adaptive KL schedule at the initial rate; the 3.1 default (1e-2)
        # lets it climb far enough to destabilize the recurrent policy.
        max_learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.995,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
        normalize_advantage_per_mini_batch=True,
        rnd_cfg=None,
        symmetry_cfg=None,
    )


@configclass
class OpenRobotNavPPORunnerDevCfg(OpenRobotNavPPORunnerCfg):
    """Development PPO configuration with reduced iterations."""

    def __post_init__(self):
        super().__post_init__()
        self.max_iterations = 300
        self.experiment_name = "openrobot_navigation_ppo_dev"
        # Recurrent rollout batches are split by environment count. Keep the dev
        # config usable with tiny smoke-test runs such as --num_envs 1 or 2.
        self.algorithm.num_mini_batches = 1
