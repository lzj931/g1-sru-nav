"""Guided actor observation and saved-layout checks without starting Isaac Sim."""

import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace as NS

import pytest
import torch
import yaml


def load(module):
    path = Path(__file__).resolve().parents[1] / "isaaclab_nav_task/navigation" / (module + ".py")
    spec = importlib.util.spec_from_file_location(path.stem, path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


guided = load("config/g1/guided_profile")
arm_profile = load("config/g1/arm_observation_profile")
arm = load("mdp/navigation/arm_observations")
obs = load("mdp/navigation/guided_observations")
validation = load("config/g1/dual_camera_validation")


@pytest.fixture
def configured(monkeypatch):
    modules = {
        "isaaclab.managers": NS(ObservationTermCfg=NS),
        "isaaclab.utils.noise": NS(AdditiveUniformNoiseCfg=NS),
        "isaaclab_nav_task.navigation.mdp.navigation": NS(guided_observations=obs),
        "isaaclab_nav_task.navigation.mdp.navigation.guided_observations": obs,
        "isaaclab_nav_task.navigation.mdp.navigation.arm_observations": arm,
        "isaaclab_nav_task.navigation.config.g1.guided_profile": guided,
    }
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    env = NS(navigation_dual_camera={"enabled": True, "actor_dimension": 5173, "critic_dimension": 8329},
             navigation_arm_observations=arm.arm_observation_contract(), commands=NS(robot_goal=NS()),
             observations=NS(policy=NS(state=NS(func=lambda _: torch.zeros(2, 13)),
                                       arm_state=NS(func=lambda _: torch.ones(2, 40)),
                                       depth_image=NS(func=lambda _: torch.full((2, 5120), 2.))),
                             critic=NS(terms="unchanged")))
    guided.apply_guided_profile(env, NS(policy=NS(num_cameras=2, arm_state_dim=40)))
    return env


def test_guided_actor_order_and_preflight(configured):
    def waypoint_observation(*, num_waypoints, spacing, distance_scale, include_progress):
        assert (num_waypoints, spacing, distance_scale, include_progress) == (5, 1., 10., False)
        return torch.arange(14).float().expand(2, -1)

    measured = torch.tensor([[0.7, -0.3, 0.04], [0.1, 0.0, -0.1]])
    processed = torch.tensor([[0.8, -0.1, -0.5], [0.0, 0.0, 0.0]])
    env = NS(cfg=configured, num_envs=2, device="cpu", scene={"robot": NS(data=NS(root_lin_vel_b=measured))},
             delay_manager=NS(enabled=False, compute_delayed_lin_vel=lambda x: x),
             command_manager=NS(get_term={"robot_goal": NS(waypoint_observation=waypoint_observation)}.__getitem__),
             action_manager=NS(get_term={"velocity_command": NS(processed_actions=processed)}.__getitem__))
    terms = configured.observations.policy
    actor = torch.cat([term.func(env) for term in vars(terms).values()], dim=-1)
    assert actor.shape == (2, 5194)
    torch.testing.assert_close(actor[:, 13:15], measured[:, :2])
    torch.testing.assert_close(actor[:, 15:18], processed)
    assert actor[:, 18:20].count_nonzero() == 0
    assert (actor[:, 34:74] == 1.).all() and (actor[:, 74:] == 2.).all()
    assert configured.commands.robot_goal.guided_clearance_m == 0.50
    assert configured.observations.critic == NS(terms="unchanged")
    assert (terms.guided_velocity.noise.n_min, terms.guided_velocity.noise.n_max) == (-0.05, 0.05)
    batch = {"policy": actor, "critic": torch.zeros(2, 8329)}
    validation._check_guided_inputs(env, batch)
    actor[:, 20:34] = 0.
    with pytest.raises(AssertionError):
        validation._check_guided_inputs(env, batch)


def test_delayed_motion_and_independent_frame_ages_after_partial_reset():
    def depth_state(lags):
        return NS(time_lags=torch.tensor(lags), buffer=NS(_circular_buffer=NS(current_length=torch.tensor([3, 0, 1]))))

    depths = {"raycast_camera": depth_state([2, 1, 0]), "waist_depth_camera": depth_state([1, 2, 2])}
    delayed = torch.randn(3, 3)
    manager = NS(enabled=True, get_or_create_depth_delay_buffer=depths.__getitem__, compute_delayed_lin_vel=lambda _: delayed)
    env = NS(step_dt=0.2, delay_manager=manager, scene={"robot": NS(data=NS(root_lin_vel_b=torch.zeros(3, 3)))})
    torch.testing.assert_close(obs.guided_body_velocity(env), delayed[:, :2])
    torch.testing.assert_close(obs.camera_ages_s(env), torch.tensor([[0.4, 0.2], [0., 0.], [0., 0.2]]))


def test_guided_checkpoint_rejects_swapped_path_and_stale_arm_layout(configured, tmp_path):
    checkpoint = tmp_path / "model_0.pt"
    params = tmp_path / "params/env.yaml"
    params.parent.mkdir()
    data = {"navigation_guided": configured.navigation_guided,
            "navigation_arm_observations": configured.navigation_arm_observations}
    params.write_text(yaml.safe_dump(data))
    assert guided.checkpoint_uses_guided_navigation(checkpoint)
    assert arm_profile.checkpoint_uses_arm_observations(checkpoint)
    data["navigation_guided"]["path_slice"] = [18, 32]
    params.write_text(yaml.safe_dump(data))
    with pytest.raises(ValueError, match="path_slice"):
        arm_profile.checkpoint_uses_arm_observations(checkpoint)
    data["navigation_guided"] = guided.guided_observation_contract()
    data["navigation_arm_observations"]["actor_slice"] = [13, 53]
    params.write_text(yaml.safe_dump(data))
    with pytest.raises(ValueError, match="actor_slice"):
        arm_profile.checkpoint_uses_arm_observations(checkpoint)


def test_guard_opt_in_and_checkpoint_restore(configured, tmp_path):
    checkpoint = tmp_path / 'model_1.pt'
    params = tmp_path / 'params/env.yaml'
    params.parent.mkdir()
    assert not configured.arm_guard_enabled
    assert guided.resolve_arm_sweep(checkpoint) == (False, False)
    assert guided.resolve_arm_sweep(None, guard=True) == (True, True)
    params.write_text(yaml.safe_dump({'arm_sweep_enabled': True}))
    assert guided.resolve_arm_sweep(checkpoint) == (True, False)
    assert guided.resolve_arm_sweep(checkpoint, guard=True) == (True, True)

    configured.simple_navigation_enabled = True
    configured.rewards = NS(simple_arm_ttc=NS())
    for guard in (True, False):
        guided.configure_arm_sweep(configured, enabled=not guard, guard=guard, diagnostics=False)
        assert configured.arm_sweep_enabled and configured.arm_sweep_diagnostics
        assert configured.navigation_failure_diagnostics
        params.write_text(yaml.safe_dump({'arm_sweep_enabled': configured.arm_sweep_enabled,
                                          'arm_guard_enabled': configured.arm_guard_enabled}))
        assert guided.resolve_arm_sweep(checkpoint, enabled=True) == (True, guard)


def test_recovery_restores_for_play_but_does_not_add_training_rewards(configured, tmp_path):
    checkpoint = tmp_path / 'model_100.pt'
    params = tmp_path / 'params/env.yaml'
    params.parent.mkdir()
    params.write_text('arm_guard_enabled: true\n')
    assert not guided.checkpoint_uses_path_recovery(checkpoint)
    params.write_text('arm_guard_enabled: true\npath_recovery_enabled: true\n')
    assert guided.checkpoint_uses_path_recovery(checkpoint)
    configured.rewards = NS()
    guided.configure_path_recovery(configured)
    assert configured.path_recovery_enabled and not hasattr(configured.rewards, 'simple_stall')
    with pytest.raises(ValueError, match='arm_guard'):
        guided.configure_path_recovery(configured, training=True)


@pytest.mark.parametrize("name,value", [("version", 2), ("waypoint_spacing_m", 0.5),
                                         ("camera_order", ["waist", "head"]), ("path_distance_scale_m", 1)])
def test_guided_detection_rejects_incompatible_saved_observations(configured, tmp_path, name, value):
    path = tmp_path / "model_1.pt"
    params = tmp_path / "params/env.yaml"
    params.parent.mkdir()
    assert not guided.checkpoint_uses_guided_navigation(path)
    params.write_text(yaml.safe_dump({"navigation_arm_observations": arm.arm_observation_contract()}))
    assert not guided.checkpoint_uses_guided_navigation(path)
    configured.navigation_guided[name] = value
    params.write_text(yaml.safe_dump({"navigation_guided": configured.navigation_guided}))
    with pytest.raises(ValueError, match=name):
        guided.checkpoint_uses_guided_navigation(path)
