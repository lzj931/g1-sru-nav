"""Opt-in G1 route-aware SRU and contact prediction, independent of Isaac Sim."""
import math

import torch
from torch import nn
from torch.nn import functional as F
from rsl_rl.algorithms import PPO
from rsl_rl.modules import ActorCriticSRU

from scripts.guided_targets import CONTACT_HORIZONS, future_contact_targets

POS_WEIGHT = 24.0


class RiskAwareActor(nn.Module):
    """Adjust the Gaussian mean before both sampling and deterministic play."""

    def __init__(self, proposal):
        super().__init__()
        self.proposal = proposal
        self.feature_dim = proposal[0].in_features
        self.predictor = nn.Sequential(
            nn.Linear(self.feature_dim + 3, 128), nn.ELU(), nn.Linear(128, 64), nn.ELU(),
            nn.Linear(64, 4 * len(CONTACT_HORIZONS)),
        )
        nn.init.constant_(self.predictor[-1].bias, -4.0)
        self.register_buffer('risk_updates', torch.zeros(()))
        # Offsets in pre-tanh NAV coordinates. Leave lateral motion learnable.
        self.register_buffer('offsets', torch.tensor([
            [0., 0., 0.], [-0.65, 0., 0.], [-0.45, 0., 0.35], [-0.45, 0., -0.35],
        ]))
        self.last_features = None
        self.last_adjustment = None
        self.auxiliary_only = False

    def logits(self, features, actions):
        return self.predictor(torch.cat((features, actions.tanh()), dim=-1))

    @staticmethod
    def scores(logits):
        # Undo the class-prior shift from positive weighting. These scores
        # are used for relative ranking, not as calibrated probabilities.
        return torch.sigmoid(logits - math.log(POS_WEIGHT))

    @torch.no_grad()
    def correction(self, features, raw):
        candidates = raw.unsqueeze(-2) + self.offsets
        states = features.unsqueeze(-2).expand(*candidates.shape[:-1], self.feature_dim)
        scores = self.scores(self.logits(states, candidates))
        risk = scores.unflatten(-1, (len(CONTACT_HORIZONS), 4)).amax(-1).mean(-1)
        # Only credit improvements over the proposal. Bound the correction to
        # the convex hull of offsets and ramp up over the first 100 rollouts.
        gain = (risk[..., :1] - risk[..., 1:]).relu() * 10.0
        weights = gain / gain.sum(-1, keepdim=True).clamp_min(1.0)
        return (self.risk_updates / 100.).clamp_max(1.) * (weights @ self.offsets[1:])

    def forward(self, features):
        raw = self.proposal(features)
        adjustment = torch.zeros_like(raw) if self.auxiliary_only else self.correction(features, raw)
        if self.training and features.ndim == 2:
            self.last_features = features.detach()
            self.last_adjustment = adjustment
        return raw + adjustment


class GuidedActorCriticSRU(ActorCriticSRU):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if ((self.num_actor_obs, self.num_critic_obs, self.num_actions, self.num_cameras,
             self.arm_state_dim, self.arm_embed_dim) != (5194, 8329, 3, 2, 40, 64)
                or self.state_dependent_std or self.actor_obs_normalization or self.critic_obs_normalization):
            raise ValueError('Expected guided G1 dual-camera SRU with actor5194 and critic8329.')
        self.path_encoder = nn.Sequential(nn.Linear(14, 32), nn.ELU(), nn.Linear(32, 14))
        self.actor = RiskAwareActor(self.actor)

    def process_actor_input(self, observations, masks, hidden_states):
        path = observations[..., 20:34]
        enriched = torch.cat((observations[..., :20], path + self.path_encoder(path), observations[..., 34:]), -1)
        return super().process_actor_input(enriched, masks, hidden_states)

    def get_actor_parameters(self):
        return super().get_actor_parameters() + list(self.path_encoder.parameters())


class GuidedPPO(PPO):
    """Fit the risk head once per rollout, outside PPO's likelihood-ratio updates."""

    def __init__(self, policy, *, base_env, **kwargs):
        super().__init__(policy, **kwargs)
        self.base_env = base_env
        self.risk_optimizer = torch.optim.Adam(policy.actor.predictor.parameters(), lr=3e-4)

    def init_storage(self, training_type, num_envs, num_transitions_per_env, obs, actions_shape):
        super().init_storage(training_type, num_envs, num_transitions_per_env, obs, actions_shape)
        shape = (num_transitions_per_env, num_envs)
        self.features = torch.empty(*shape, self.policy.actor.feature_dim, device=self.device)
        self.contacts = torch.empty(*shape, 4, dtype=torch.bool, device=self.device)
        self.adjustments = torch.empty(*shape, 3, device=self.device)

    def process_env_step(self, obs, rewards, dones, extras):
        step, contacts = getattr(self.base_env, '_guided_contacts', (None, None))
        if step != self.base_env.common_step_counter or contacts is None:
            raise RuntimeError('Missing current pre-reset contact snapshot for guided navigation.')
        index = self.storage.step
        self.contacts[index].copy_(contacts)
        self.features[index].copy_(self.policy.actor.last_features)
        self.adjustments[index].copy_(self.policy.actor.last_adjustment)
        super().process_env_step(obs, rewards, dones, extras)

    def update(self):
        if self.storage.step != self.contacts.shape[0]:
            raise RuntimeError('Incomplete guided rollout.')
        targets, valid = future_contact_targets(self.contacts, self.storage.dones[..., 0])
        actions = self.storage.actions.clone().flatten(0, 1)
        features = self.features.flatten(0, 1)
        targets, valid = targets.flatten(0, 1), valid.flatten(0, 1)
        losses = super().update()
        actor = self.policy.actor
        # Score unseen transitions before fitting. The input contains only the
        # causal actor features and the action actually sampled at that time.
        with torch.no_grad():
            losses['risk_adjustment_l2'] = self.adjustments.norm(dim=-1).mean().item()
            scores = actor.scores(actor.logits(features, actions))
            positives = valid & targets.bool()
            negatives = valid & ~targets.bool()
            for name, mask in [('risk_contact_score', positives), ('risk_clear_score', negatives)]:
                if mask.any():
                    losses[name] = scores[mask].mean().item()
        weight = targets.new_tensor(POS_WEIGHT)
        total = targets.new_zeros(())
        for indices in torch.randperm(len(actions), device=self.device).chunk(self.num_mini_batches):
            logits = actor.logits(features[indices], actions[indices])
            bce = F.binary_cross_entropy_with_logits(logits, targets[indices], pos_weight=weight, reduction='none')
            subtotal = (bce * valid[indices]).sum()
            total += subtotal.detach()
            self.risk_optimizer.zero_grad(set_to_none=True)
            (subtotal / valid[indices].sum().clamp_min(1)).backward()
            nn.utils.clip_grad_norm_(actor.predictor.parameters(), 1.0)
            self.risk_optimizer.step()
        self.risk_optimizer.zero_grad(set_to_none=True)
        actor.risk_updates.add_(1)
        losses['risk_bce'] = (total / valid.sum().clamp_min(1)).item()
        return losses

    def get_extra_checkpoint_state(self):
        return {'risk_optimizer_state_dict': self.risk_optimizer.state_dict()}

    def load_extra_checkpoint_state(self, checkpoint, load_optimizer=True):
        if load_optimizer:
            self.risk_optimizer.load_state_dict(checkpoint['risk_optimizer_state_dict'])
