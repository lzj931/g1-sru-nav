"""Inference-only arm feature checks, used by the existing real-scene preflight."""
import torch


def validate_arm_observations(base, policy, observations):
    from isaaclab_nav_task.navigation.mdp.navigation.arm_observations import navigation_arm_state
    expected = navigation_arm_state(base)
    assert expected.shape == (base.num_envs, 40) and torch.isfinite(expected).all()
    arm_slice = [34, 74] if getattr(base.cfg, "navigation_guided", {}).get("enabled") else [13, 53]
    torch.testing.assert_close(observations["policy"][:, slice(*arm_slice)], expected)
    torch.testing.assert_close(observations["critic"][:, 32:72], expected)
    assert policy.arm_state_dim == 40 and policy.arm_embed_dim == 64
    assert policy.arm_encoder_a[0].in_features == 40
    encoded = policy.arm_encoder_a(expected)
    shifted = policy.arm_encoder_a(expected + .05)
    assert (encoded - shifted).abs().max() > 0
    return dict(dimension=40, actor_slice=arm_slice, critic_slice=[32,72],
                finite=True, live_measurements_match=True, arm_encoder_responds=True,
                low_level_changed=False, caveat="Feature wiring check; a neutral newly migrated branch still needs training.")
