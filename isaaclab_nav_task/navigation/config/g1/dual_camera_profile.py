"""Explicit head+waist navigation profile; reuse existing SRU fusion."""
from __future__ import annotations


def apply_dual_camera_profile(env_cfg, agent_cfg):
    if not getattr(env_cfg,'simple_navigation_enabled',False):
        raise ValueError('--dual_camera requires room_avoidance_simple7.')
    if getattr(env_cfg.scene,'waist_depth_camera',None) is None:
        raise ValueError('Install the waist camera before enabling dual-camera observations.')
    if env_cfg.use_low_level_depth_latent:
        raise ValueError('Dual-camera navigation requires --loco_latent off.')
    if env_cfg.actions.velocity_command.locomotion_profile != 'dd_gait':
        raise ValueError('This dual-camera experiment requires the existing frozen DD gait controller.')
    if (agent_cfg.policy.actor_obs_normalization or agent_cfg.policy.critic_obs_normalization
            or agent_cfg.policy.height_in_actor or agent_cfg.policy.bev_raw_dims is not None):
        raise ValueError('Dual-camera warm start requires the standard unnormalized G1 student.')
    from isaaclab_nav_task.navigation.mdp.navigation.dual_camera_observations import dual_depth_actor,dual_depth_critic
    env_cfg.observations.policy.depth_image.func = dual_depth_actor
    env_cfg.observations.critic.depth_image.func = dual_depth_critic
    agent_cfg.policy.num_cameras = 2
    env_cfg.navigation_waist_camera_policy_input = True
    env_cfg.navigation_dual_camera = {
        'enabled': True, 'version': 1, 'camera_order':['head','waist'],
        'head_sensor':'raycast_camera','waist_sensor':'waist_depth_camera',
        'actor_dimension':5133,'critic_dimension':8289,'features_per_camera':2560,
        'waist_frame':'full frame, no locomotion half-image crop',
        'waist_source_width_height':[36,48],'waist_encoder_width_height':[64,40],
        'waist_resize':'bilinear, valid weights > .999; invalid pixels zero',
        'waist_depth_range_m':[.2,2.], 'waist_encoder':'shared frozen head VAE; metric input, no extra disparity noise',
        'actor_visual_delay':'independent per-camera delay buffers; reset with environment',
    }
    print('[G1] DUAL CAMERA NAV enabled: head2560 + waist2560 + state13 = actor5133; '
          'critic8289; SRU num_cameras=2; frozen DD gait unchanged.',flush=True)
