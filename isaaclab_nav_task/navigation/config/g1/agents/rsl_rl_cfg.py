"""RSL-RL agent configurations for Unitree G1 navigation tasks."""

from isaaclab.utils import configclass

from isaaclab_nav_task.navigation.config.rl_cfg import (
    RslRlOnPolicyRunnerCfg,
    RslRlPpoActorCriticCfg,
    RslRlPpoAlgorithmCfg,
)


@configclass
class G1NavPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    """PPO runner configuration for G1 high-level navigation."""

    num_steps_per_env = 16
    max_iterations = 15000
    save_interval = 200
    logger = "tensorboard"
    seed = 60
    wandb_project = "isaaclab_nav_g1"
    experiment_name = "g1_navigation_ppo"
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
        # Preserve the stable pre-3.1 optimization scale after the upstream loss/schedule changes.
        value_loss_coef=0.01,
        use_clipped_value_loss=True,
        clip_param=0.2,
        value_clip_param=0.2,
        entropy_coef=0.0,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-3,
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
class G1NavPPORunnerDevCfg(G1NavPPORunnerCfg):
    """Development PPO configuration with reduced iterations."""

    def __post_init__(self):
        super().__post_init__()
        self.max_iterations = 300
        self.experiment_name = "g1_navigation_ppo_dev"
        # Recurrent rollout batches are split by environment count. Keep the dev
        # config usable with tiny smoke-test runs such as --num_envs 1 or 2.
        self.algorithm.num_mini_batches = 1


@configclass
class G1NavTeacherPPORunnerCfg(G1NavPPORunnerCfg):
    """PPO runner for the privileged teacher with egocentric depth.

    The actor sees the planner-published waypoint path, privileged clean base velocity,
    and the high-level egocentric depth image (optionally the legacy locomotion latent). It does not receive
    the bird's-eye heightscan; the critic still receives that height branch.
    """

    def __post_init__(self):
        super().__post_init__()
        self.experiment_name = "g1_navigation_teacher_ppo"
        self.wandb_project = "isaaclab_nav_g1_teacher"
        self.policy.num_cameras = 1
        self.algorithm.learning_rate = 3.0e-4
        self.algorithm.max_learning_rate = 3.0e-4


@configclass
class G1NavTeacherPPORunnerDevCfg(G1NavTeacherPPORunnerCfg):
    """Development teacher config with reduced iterations for smoke tests."""

    def __post_init__(self):
        super().__post_init__()
        self.max_iterations = 300
        self.experiment_name = "g1_navigation_teacher_ppo_dev"
        self.algorithm.num_mini_batches = 1


@configclass
class G1NavTeacherLegacyResetPPORunnerCfg(G1NavTeacherPPORunnerCfg):
    """Teacher A/B arm reproducing the pre-3.1 random hidden-state reset."""

    def __post_init__(self):
        super().__post_init__()
        self.experiment_name = "g1_navigation_teacher_ppo_legacy_reset"
        self.policy.random_hidden_state_reset = True


@configclass
class G1NavTeacherLegacyResetPPORunnerDevCfg(G1NavTeacherLegacyResetPPORunnerCfg):
    """Development teacher A/B arm with the legacy recurrent reset."""

    def __post_init__(self):
        super().__post_init__()
        self.max_iterations = 300
        self.experiment_name = "g1_navigation_teacher_ppo_legacy_reset_dev"
        self.algorithm.num_mini_batches = 1


@configclass
class G1NavDistilledStudentRunnerCfg(G1NavPPORunnerCfg):
    """Deployable SRU student produced by privileged-teacher distillation.

    The network architecture is intentionally identical to :class:`G1NavPPORunnerCfg` so
    distilled checkpoints can be evaluated, exported, or used to initialize a later PPO
    fine-tuning run without converting their model state.
    """

    def __post_init__(self):
        super().__post_init__()
        self.experiment_name = "g1_navigation_student_distill"
        self.wandb_project = "isaaclab_nav_g1_distill"


@configclass
class G1NavDeterministicDistillationCfg:
    """Online behavior-cloning/DAgger settings for the deterministic SRU student."""

    max_iterations: int = 10000
    # The critic is not evaluated during BC, but the full student module keeps the normal
    # critic shape so its checkpoint remains directly compatible with PPO/play runners.
    critic_obs_dim: int = 5729
    num_steps_per_env: int = 16
    num_learning_epochs: int = 1
    num_mini_batches: int = 4
    learning_rate: float = 3.0e-4
    weight_decay: float = 0.0
    max_grad_norm: float = 1.0
    loss_type: str = "mse"
    action_loss_weights: tuple[float, float, float] = (1.0, 1.0, 1.0)

    # Episode-level DAgger schedule.  During warm-up every environment is controlled by
    # the teacher.  Afterwards newly reset episodes are progressively assigned to the
    # student while the teacher continues to label every visited state.
    student_action_prob_start: float = 0.0
    student_action_prob_end: float = 1.0
    student_action_warmup_iterations: int = 500
    student_action_ramp_iterations: int = 2500

    storage_dtype: str = "float16"
    save_interval: int = 200
    log_interval: int = 10
    init_at_random_ep_len: bool = True
    experiment_name: str = "g1_navigation_student_distill"
