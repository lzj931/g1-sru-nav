"""CPU regression checks for the opt-in live arm-sweep preflight verifier."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace as NS

import pytest
import torch


path = Path(__file__).resolve().parents[1] / 'isaaclab_nav_task/navigation/config/g1/dual_camera_validation.py'
spec = importlib.util.spec_from_file_location('dual_validation', path)
validation = importlib.util.module_from_spec(spec)
spec.loader.exec_module(validation)


def setup_case():
    # Wrist local x points toward positive y, to catch an unrotated hand offset.
    names = [f'{side}_{part}_link' for side in ('left', 'right') for part in ('wrist_yaw', 'elbow', 'shoulder_pitch')]
    data = NS(body_link_pos_w=torch.zeros(4, 6, 3),
              body_link_quat_w=torch.tensor([.5**.5, 0., 0., .5**.5]).expand(4, 6, 4))
    robot = NS(body_names=names, data=data)
    decision = dict(valid=torch.tensor([True, True, True, False]), override=torch.tensor([False, True, False, False]),
                    choice=torch.tensor([4, 0, 0, 3]), blocked=torch.tensor([False, False, False, True]),
                    clearance=torch.ones(4, 6), current_clearance=torch.ones(4), predicted_command=torch.ones(4, 3))
    base = NS(num_envs=4, scene={'robot':robot}, _arm_sweep_decision=decision)
    commands = decision['predicted_command'].clone()
    commands[1:3] = 0.  # Override, then an environment that auto-reset after done.
    nodes = torch.zeros(4, 2, 4, 3)
    nodes[:, :, 3, 1] = .1
    nodes[2] = 100.  # Stale rigid-link buffers from a done environment must be ignored.
    return base, NS(processed_actions=commands), torch.tensor([[0], [0], [1], [0]]), None, lambda _: nodes


def test_checks_only_live_commands_and_counts_usable_frames():
    result = validation._check_sweep_step(*setup_case())
    assert result['commands_checked'] == 2 and result['valid_env_steps'] == 1
    assert result['blocked_env_steps'] == 1 and result['max_fk_error_m'] < 1e-6


@pytest.mark.parametrize('fault', ['stale', 'hand', 'velocity', 'nan', 'invalid_depth_motion'])
def test_rejects_inconsistent_sweep(fault):
    base, action, dones, previous, nodes = setup_case()
    if fault == 'stale':
        previous = base._arm_sweep_decision
    if fault == 'hand':
        nodes(None)[0, 1, 3, 1] -= .01
    if fault == 'velocity':
        action.processed_actions[0, 0] += .01
    if fault == 'nan':
        base._arm_sweep_decision['clearance'][0, 2] = torch.nan
    if fault == 'invalid_depth_motion':
        base._arm_sweep_decision['choice'][3] = 0
    with pytest.raises(AssertionError):
        validation._check_sweep_step(base, action, dones, previous, nodes)
