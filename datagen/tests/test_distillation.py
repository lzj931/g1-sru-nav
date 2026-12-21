"""Pure-PyTorch checks for deterministic distillation tensor plumbing."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn


def _load_distillation_module():
    root = Path(__file__).resolve().parents[2]
    path = root / "isaaclab_nav_task" / "navigation" / "distillation.py"
    spec = importlib.util.spec_from_file_location("navigation_distillation_test_module", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


distillation = _load_distillation_module()


def test_teacher_policy_slice_produces_exact_student_layout():
    dims = ((3,), (3,), (3,), (3,), (4,), (14,), (32,), (64, 5, 8))
    slices = distillation.build_term_slices(distillation.TEACHER_POLICY_TERMS, dims)
    teacher = torch.arange(2622, dtype=torch.float32).unsqueeze(0)

    student = distillation.select_observation_terms(
        teacher, slices, distillation.STUDENT_POLICY_TERMS
    )

    expected = torch.cat((teacher[:, 3:16], teacher[:, 30:]), dim=-1)
    assert student.shape == (1, 2605)
    assert torch.equal(student, expected)


def test_dagger_probability_respects_warmup_and_ramp():
    cfg = SimpleNamespace(
        student_action_prob_start=0.0,
        student_action_prob_end=1.0,
        student_action_warmup_iterations=2,
        student_action_ramp_iterations=4,
    )

    probabilities = [distillation.dagger_student_probability(i, cfg) for i in range(7)]

    assert probabilities == [0.0, 0.0, 0.0, 0.25, 0.5, 0.75, 1.0]


def test_zero_done_actor_hidden_only_clears_finished_environments():
    hidden = torch.ones(1, 3, 2)
    cell = torch.full((1, 3, 2), 2.0)
    policy = SimpleNamespace(memory_a=SimpleNamespace(hidden_states=(hidden, cell)))

    distillation.zero_done_actor_hidden(policy, torch.tensor([False, True, False]))

    new_hidden, new_cell = policy.memory_a.hidden_states
    assert torch.equal(new_hidden[:, 0], torch.ones(1, 2))
    assert torch.equal(new_hidden[:, 1], torch.zeros(1, 2))
    assert torch.equal(new_hidden[:, 2], torch.ones(1, 2))
    assert torch.equal(new_cell[:, 1], torch.zeros(1, 2))


def test_actor_critic_factory_uses_rsl_rl_31_tensordict_contract(monkeypatch):
    class NewStylePolicy(nn.Module):
        def __init__(self, observations, obs_groups, num_actions, marker):
            super().__init__()
            self.observations = observations
            self.obs_groups = obs_groups
            self.num_actions = num_actions
            self.marker = marker
            self.memory_a = SimpleNamespace(hidden_states=None)

        def act_inference(self, observations):
            return observations[..., : self.num_actions]

    monkeypatch.setattr(distillation.rsl_modules, "NewStylePolicy", NewStylePolicy, raising=False)
    cfg = {
        "obs_groups": {"policy": ["policy"], "critic": ["critic"]},
        "policy": {"class_name": "NewStylePolicy", "marker": "native-3.1"},
    }

    policy = distillation._make_actor_critic(
        cfg,
        num_actor_obs=17,
        num_critic_obs=23,
        num_actions=3,
        device="cpu",
    )

    assert policy.observations.batch_size == torch.Size([1])
    assert policy.observations["policy"].shape == (1, 17)
    assert policy.observations["critic"].shape == (1, 23)
    assert policy.obs_groups == cfg["obs_groups"]
    assert policy.num_actions == 3
    assert policy.marker == "native-3.1"
