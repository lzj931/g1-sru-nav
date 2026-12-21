"""Exercise SRU, recurrent PPO and checkpoint reload with CPU synthetic transitions."""
import importlib.util
from pathlib import Path
import sys

import pytest
import torch
from tensordict import TensorDict
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'external/sru-navigation-learning'))
from scripts.guided_policy import RiskAwareActor
from scripts.arm_state_transfer import load_arm_aware_weights


def load(path):
    spec = importlib.util.spec_from_file_location(Path(path).stem, ROOT / path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


runner_cls = load('isaaclab_nav_task/navigation/training_metrics.py').GuidedNavigationRunner


class MockEnv:
    num_envs, num_actions, step_dt, device, common_step_counter = 4, 3, 0.2, 'cpu', 0

    @property
    def unwrapped(self):
        return self

    def get_observations(self):
        return TensorDict({'policy': torch.randn(4, 5194) * .1, 'critic': torch.randn(4, 8329) * .1}, [4])

    def step(self, actions):
        self.common_step_counter += 1
        contacts = torch.zeros(4, 4, dtype=torch.bool)
        if self.common_step_counter % 7 == 0:
            contacts[0, 0] = True
        self._guided_contacts = (self.common_step_counter, contacts)
        return self.get_observations(), -actions.square().mean(-1), contacts.any(-1).long(), {}


def config():
    return dict(obs_groups={'policy': ['policy'], 'critic': ['critic']}, num_steps_per_env=8, save_interval=100,
                policy=dict(class_name='ActorCriticSRU', actor_hidden_dims=[32, 16], critic_hidden_dims=[32, 16],
                            rnn_hidden_dim=32, num_cameras=2, arm_state_dim=40, dropout=.2, init_noise_std=.6),
                algorithm=dict(class_name='PPO', num_learning_epochs=2, num_mini_batches=2))


def test_recurrent_updates_and_strict_play_roundtrip(tmp_path, monkeypatch):
    torch.manual_seed(60)
    env = MockEnv()
    runner = runner_cls(env, config())
    policy = runner.alg.policy
    initial_path = policy.path_encoder[0].weight.detach().clone()
    initial_risk = policy.actor.predictor[-1].weight.detach().clone()
    runner.learn(2)
    assert policy.actor.risk_updates.item() == 2
    assert not torch.equal(initial_path, policy.path_encoder[0].weight)
    assert not torch.equal(initial_risk, policy.actor.predictor[-1].weight)
    assert all(torch.isfinite(p).all() for p in policy.parameters())
    checkpoint = tmp_path / 'model_1.pt'
    runner.save(str(checkpoint))
    replay = runner_cls(env, config())
    for name in ('config.g1.guided_profile', 'config.g1.arm_observation_profile', 'mdp.navigation.arm_observations'):
        module = load('isaaclab_nav_task/navigation/' + name.replace('.', '/') + '.py')
        monkeypatch.setitem(sys.modules, 'isaaclab_nav_task.navigation.' + name, module)
    with pytest.raises(ValueError, match='5194'):
        load_arm_aware_weights(replay.alg.policy, checkpoint)
    contract = sys.modules['isaaclab_nav_task.navigation.config.g1.guided_profile'].guided_observation_contract()
    arm = module.arm_observation_contract()
    arm.update(actor_slice=contract['arm_slice'], actor_dimension=contract['actor_dimension'])
    (tmp_path / 'params').mkdir()
    (tmp_path / 'params/env.yaml').write_text(yaml.safe_dump(dict(navigation_guided=contract,
                                                                  navigation_arm_observations=arm)))
    assert load_arm_aware_weights(replay.alg.policy, checkpoint)['mode'] == 'guided5194_model_only'
    obs = env.get_observations()
    with torch.inference_mode():
        policy.reset()
        a = runner.get_inference_policy()(obs)
        b = replay.get_inference_policy()(obs)
        torch.testing.assert_close(a, b)
        policy.reset()
        policy.act(obs)
        torch.testing.assert_close(a, policy.action_mean)


def test_sweep_keeps_risk_head_auxiliary_and_preserves_checkpoint_keys():
    from types import SimpleNamespace
    env = MockEnv()
    base = runner_cls(env, config()).alg.policy
    env.cfg = SimpleNamespace(arm_sweep_enabled=True)
    new = runner_cls(env, config()).alg.policy
    new.load_state_dict(base.state_dict(), strict=True)
    assert new.actor.auxiliary_only and not base.actor.auxiliary_only
    new.actor.risk_updates.fill_(200)
    features = torch.randn(4, new.actor.feature_dim)
    torch.testing.assert_close(new.actor(features), new.actor.proposal(features))


def test_risk_ranking_warms_up_and_prefers_safer_turn_without_locking_vy():
    head = RiskAwareActor(torch.nn.Sequential(torch.nn.Linear(5, 3)))
    x = torch.zeros(2, 5)
    raw = head.proposal(x)
    head.logits = lambda features, actions: torch.full((*actions.shape[:-1], 12), 8.)
    head.risk_updates.fill_(100)
    torch.testing.assert_close(head(x), raw)
    def left_safe(features, actions):
        logits = torch.full((*actions.shape[:-1], 12), 8.)
        logits[:, 2] = -8.
        return logits
    head.logits = left_safe
    head.risk_updates.zero_()
    torch.testing.assert_close(head(x), raw)
    head.risk_updates.fill_(100)
    torch.testing.assert_close(head(x) - raw, torch.tensor([[-.45, 0., .35]]).expand(2, -1))
