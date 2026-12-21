"""Strict dual-camera NAV warm-start with a new, initially neutral arm branch.

No optimizer restoration. Never drops arbitrary mismatches. SRU linear_all
contains [old input, hidden]; insert new columns BEFORE hidden-state columns.
"""
from pathlib import Path
import torch


def load_arm_aware_weights(policy, checkpoint_path):
    guided = policy.num_actor_obs == 5194
    if (policy.num_cameras != 2 or policy.num_actor_obs not in (5173, 5194) or policy.num_critic_obs != 8329
            or policy.arm_state_dim != 40 or policy.arm_embed_dim != 64
            or policy.actor_obs_normalization or policy.critic_obs_normalization):
        raise ValueError("Expected unnormalized arm40 dual-camera actor5173 or guided5194, critic8329.")
    if guided:
        from isaaclab_nav_task.navigation.config.g1.guided_profile import checkpoint_uses_guided_navigation
        if not checkpoint_uses_guided_navigation(checkpoint_path):
            raise ValueError("Guided NAV requires a 5194-D checkpoint with its saved contract.")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    source = dict(checkpoint["model_state_dict"])
    target = policy.state_dict()
    if "std" in source and "log_std" in target and "log_std" not in source:
        source["log_std"] = source.pop("std").clamp_min(1e-7).log()
    cameras = int(source["attn_image_net.pos_encoding"].shape[2])
    if cameras != 2 or int(source["attn_critic_image_net.pos_encoding"].shape[2]) != 2:
        raise ValueError("Arm warm-start requires an existing dual-camera checkpoint.")
    prefix = ("arm_encoder_a.", "arm_encoder_c.")
    fresh = not any(name.startswith(prefix) for name in source)
    if guided and fresh:
        raise ValueError("Cannot expand a legacy checkpoint into guided NAV.")
    if not fresh:
        from isaaclab_nav_task.navigation.config.g1.arm_observation_profile import checkpoint_uses_arm_observations
        if not checkpoint_uses_arm_observations(checkpoint_path):
            raise ValueError("An arm-aware checkpoint requires its saved arm observation contract.")
    new_keys = {name for name in target if name.startswith(prefix)} if fresh else set()
    if set(source) | new_keys != set(target) or set(source) & new_keys:
        raise ValueError("Unexpected source/target keys; refusing partial arm transfer.")
    query_names = {"attn_image_net.info_proj.0.weight", "attn_critic_image_net.info_proj.0.weight",
                   "attn_height_net.info_proj.0.weight"}
    old_actor_input = policy.mlp_input_dim_actor - policy.arm_embed_dim
    old_critic_input = policy.mlp_input_dim_critic - policy.arm_embed_dim
    inserts = {
        "memory_a.rnn.cells.0.linear_all.weight": old_actor_input,
        "memory_a.rnn.cells.0.transform_gate.weight": old_actor_input,
        "memory_c.rnn.cells.0.linear_all.weight": old_critic_input,
        "memory_c.rnn.cells.0.transform_gate.weight": old_critic_input,
    }
    converted, expanded = {}, []
    for name, expected in target.items():
        if name in new_keys:
            # Normal random encoder initialization; only its outbound weights
            # are neutral. Zeroing BOTH encoder and outbound weights kills learning.
            value = expected.detach().cpu().clone()
        else:
            value = source[name]
            if fresh and (name in query_names or name in inserts):
                if value.ndim != 2 or value.shape[0] != expected.shape[0] or value.shape[1] + 64 != expected.shape[1]:
                    raise ValueError("Invalid arm expansion shape: " + name)
                offset = value.shape[1] if name in query_names else inserts[name]
                if not 0 < offset <= value.shape[1]:
                    raise ValueError("Invalid SRU insertion offset: " + name)
                value = torch.cat((value[:, :offset], value.new_zeros(value.shape[0], 64), value[:, offset:]), dim=1)
                expanded.append(name)
        if value.shape != expected.shape or value.dtype != expected.dtype:
            raise ValueError(f"Unmapped arm state shape/dtype: {name}: {value.shape} -> {expected.shape}")
        if not torch.isfinite(value).all():
            raise ValueError("Non-finite checkpoint tensor: " + name)
        converted[name] = value
    policy.load_state_dict(converted, strict=True)
    return dict(mode="guided5194_model_only" if guided else "dual_to_arm40" if fresh else "arm40_model_only",
        source_checkpoint=str(Path(checkpoint_path)),
        source_iteration=int(checkpoint.get("iter", -1)), actor_dimension=policy.num_actor_obs, critic_dimension=8329,
        source_camera_count=2, target_camera_count=2, arm_state_dimension=40,
        new_parameters=sorted(new_keys), expanded_tensors=sorted(expanded),
        legacy_weights_preserved=True, arm_initially_neutral=fresh, optimizer_resumed=False, navigation_iteration=0)
