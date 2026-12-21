"""Build collision prediction labels from completed navigation transitions."""

import torch


CONTACT_HORIZONS = (2, 4, 6)


def future_contact_targets(contacts: torch.Tensor, dones: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return [T, B, 12] float targets and Boolean masks for a PPO rollout.

    The first four columns predict contact within two transitions, including
    the action taken at this row. Each horizon uses left arm, right arm, leg,
    base order. A terminal transition completes its window even when the
    horizon is longer, while a rollout cut in a live episode censors it.
    """
    if contacts.ndim != 3 or contacts.shape[-1] != 4 or dones.shape != contacts.shape[:2]:
        raise ValueError("Expected contacts [T, B, 4] and dones [T, B]")

    contacts = contacts.bool()
    done = dones.bool().unsqueeze(-1)
    hits = contacts
    complete = torch.ones_like(done)
    targets, masks = [], []
    # Extend all windows by one transition at once. Each row inherits the
    # next row's shorter window only if this transition did not end the episode.
    for width in range(2, max(CONTACT_HORIZONS) + 1):
        next_hits = torch.cat((hits[1:], torch.zeros_like(hits[:1])), dim=0)
        next_complete = torch.cat((complete[1:], torch.zeros_like(complete[:1])), dim=0)
        hits = contacts | (~done & next_hits)
        complete = done | next_complete
        if width in CONTACT_HORIZONS:
            targets.append(hits)
            masks.append(complete.expand_as(hits))
    return torch.cat(targets, dim=-1).float(), torch.cat(masks, dim=-1)
