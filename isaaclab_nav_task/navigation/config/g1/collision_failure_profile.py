"""Contact failure for new simple-navigation training, restored explicitly in play."""
from __future__ import annotations

import math
from pathlib import Path


def apply_collision_failure_profile(env_cfg, *, penalty=200.0):
    if not getattr(env_cfg, 'simple_navigation_enabled', False):
        raise ValueError('Collision failure requires the simple navigation profile.')
    penalty = float(penalty)
    if not math.isfinite(penalty) or penalty <= 0:
        raise ValueError('Collision penalty must be finite and positive.')
    from isaaclab.managers import RewardTermCfg, TerminationTermCfg
    from isaaclab_nav_task.navigation.mdp.navigation import simple_navigation_rewards as rewards

    env_cfg.terminations.avoidance_collision = TerminationTermCfg(
        func=rewards.collision_termination, time_out=False)
    env_cfg.rewards.simple_collision = RewardTermCfg(func=rewards.collision_cost, weight=-penalty)
    env_cfg.navigation_collision_failure = {
        'enabled': True, 'version': 1, 'penalty': penalty,
        'termination': 'avoidance_collision', 'time_out': False,
        'leg_contact_threshold_n': 5.0, 'upper_contact_threshold_n': 1.0,
        'base_contact_threshold_n': 1.0,
        'geometry_only_terminates': False,
        'detection_interval': 'navigation step (0.2s); existing contact sensor history',
        'failure_cost_priority': 'collision > fall; do not stack terminal safety/fall costs',
    }
    print(f'[G1] Collision failure: limb/trunk contact ends the episode immediately at NAV detection; '
          f'one-shot reward=-{penalty:g}; timeout=False; geometry-only and soft-clearance rules retained.', flush=True)


def restore_collision_failure_profile(env_cfg, checkpoint):
    """Historical checkpoints keep their original rules unless metadata opts in."""
    if checkpoint is None:
        return False
    path = Path(checkpoint).parent / 'params/env.yaml'
    if not path.is_file():
        return False
    import yaml
    config = yaml.load(path.read_text(), Loader=yaml.BaseLoader) or {}
    metadata = config.get('navigation_collision_failure', {}) or {}
    if str(metadata.get('enabled', 'false')).lower() != 'true':
        return False
    apply_collision_failure_profile(env_cfg, penalty=float(metadata['penalty']))
    return True
