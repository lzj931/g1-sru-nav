"""Regression tests for SRU hidden-state reset semantics."""

import torch

from rsl_rl.modules.actor_critic_sru import MemorySRU


def _memory_with_states() -> MemorySRU:
    memory = MemorySRU.__new__(MemorySRU)
    torch.nn.Module.__init__(memory)
    states = torch.tensor([[[10.0], [20.0], [30.0]]])
    memory.hidden_states = (states.clone(), states.clone() + 1.0)
    return memory


def test_hidden_state_reset_zeros_terminated_environments():
    memory = _memory_with_states()

    memory.reset(torch.tensor([True, False, True]))

    expected_h = torch.tensor([[[0.0], [20.0], [0.0]]])
    expected_c = torch.tensor([[[0.0], [21.0], [0.0]]])
    assert torch.equal(memory.hidden_states[0], expected_h)
    assert torch.equal(memory.hidden_states[1], expected_c)


def test_hidden_state_reset_can_reproduce_legacy_random_copy(monkeypatch):
    memory = _memory_with_states()

    def _fixed_indices(low, high, size, device):
        assert (low, high, size) == (0, 3, (2,))
        return torch.tensor([1, 1], device=device)

    monkeypatch.setattr(torch, "randint", _fixed_indices)
    memory.reset(torch.tensor([True, False, True]), use_random_init=True)

    expected_h = torch.tensor([[[20.0], [20.0], [20.0]]])
    expected_c = torch.tensor([[[21.0], [21.0], [21.0]]])
    assert torch.equal(memory.hidden_states[0], expected_h)
    assert torch.equal(memory.hidden_states[1], expected_c)


def test_hidden_state_reset_without_dones_clears_all_state():
    memory = _memory_with_states()

    memory.reset()

    assert memory.hidden_states is None
