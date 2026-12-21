"""Explicit 2605->2573 G1 SRU warm start, without locomotion feature inputs.

This is parameter transfer, not optimizer resumption or behavior equivalence to
the source with its real 32-D latent. The projected actor equals the old actor
when that latent is zero; subsequent adaptation is required.
"""
import torch


def transfer_without_loco_latent(policy, checkpoint_path):
    if (policy.actor_proprioceptive_input_dim != 13 or policy.num_cameras != 1
            or policy.num_actor_height_obs != 0 or policy.actor_obs_normalization):
        raise ValueError("Latent removal transfer supports the 2573-D, single-camera G1 student only.")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    source = checkpoint["model_state_dict"]
    target = policy.state_dict()
    if set(source) != set(target):
        raise ValueError("Source/target SRU state keys differ; refusing a partial checkpoint load.")
    projections = {
        "attn_image_net.info_proj.0.weight": (13, 45),
        "memory_a.rnn.cells.0.linear_all.weight": (77, 109),
        "memory_a.rnn.cells.0.transform_gate.weight": (77, 109),
    }
    converted = {}
    for name, expected in target.items():
        value = source[name]
        if name in projections:
            start, stop = projections[name]
            if value.ndim != 2 or value.shape[0] != expected.shape[0] or value.shape[1] != expected.shape[1] + 32:
                raise ValueError(f"Unexpected source/target shape for latent transfer: {name}: {value.shape} -> {expected.shape}")
            # SRU input order is [64 image, 13 proprio/goal, 32 loco, hidden].
            # Preserve the hidden-state columns; dropping the last 32 is WRONG.
            value = torch.cat((value[:, :start], value[:, stop:]), dim=1)
        if value.shape != expected.shape:
            raise ValueError(f"Unmapped state shape change: {name}: {value.shape} -> {expected.shape}")
        if not torch.isfinite(value).all():
            raise ValueError(f"Non-finite source tensor: {name}")
        converted[name] = value
    policy.load_state_dict(converted, strict=True)
    return {"mode": "remove_loco_latent", "source_checkpoint": str(checkpoint_path),
            "source_iteration": int(checkpoint.get("iter", -1)),
            "source_actor_dimension": 2605, "actor_dimension": 2573,
            "projected_tensors": list(projections), "optimizer_resumed": False}
