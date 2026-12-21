"""Read the saved adaptive learning rate without restoring old Adam/curriculum state."""
import math


def checkpoint_learning_rate(checkpoint, minimum, maximum):
    import torch
    saved = torch.load(checkpoint, map_location='cpu', weights_only=False)
    groups = saved.get('optimizer_state_dict', {}).get('param_groups', [])
    if not groups:
        raise ValueError('Checkpoint has no saved learning rate; specify --learning_rate explicitly.')
    rates = [float(group['lr']) for group in groups]
    if any(not math.isfinite(rate) or rate <= 0 for rate in rates) or len(set(rates)) != 1:
        raise ValueError('Checkpoint must have a finite, positive, shared optimizer learning rate.')
    return min(max(rates[0], minimum), maximum)
