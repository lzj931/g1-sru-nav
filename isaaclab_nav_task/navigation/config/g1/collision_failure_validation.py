"""Controlled contact-sensor injection through real termination/reward/reset managers."""
import torch


def validate_collision_managers(env):
    """No PPO update. Synthetic force injection is not a physical collision trial."""
    base = env.unwrapped
    config = base.cfg.navigation_collision_failure
    assert config['enabled'] and config['penalty'] == 200.
    assert 'avoidance_collision' in base.termination_manager.active_terms
    assert not base.termination_manager.get_term_cfg('avoidance_collision').time_out
    assert base.reward_manager.get_term_cfg('simple_collision').weight == -200.
    with torch.inference_mode():
        env.reset()
        sensor = base.scene.sensors['contact_forces']
        wrist = next(i for i, name in enumerate(sensor.body_names) if 'wrist' in name)
        shoulder = next(i for i, name in enumerate(sensor.body_names) if 'shoulder' in name)
        # Stay in the sampled safe spawn; all mutations below are a controlled
        # sensor-level test. No scene impact, force application, or learner step.
        forces = sensor.data.net_forces_w_history
        forces.zero_()
        forces[0, :, wrist, 0] = 10.
        forces[0, :, shoulder, 0] = 10.
        base.common_step_counter += 1
        base.episode_length_buf[0] = 2
        dones = base.termination_manager.compute()
        assert dones[0]
        assert base.termination_manager.get_term('avoidance_collision')[0]
        assert base.termination_manager.terminated[0]
        assert not base.termination_manager.get_term('early_termination')[0]
        base.reward_manager.compute(dt=base.step_dt)
        terms = base.reward_manager.active_terms
        rewards = {name: float(base.reward_manager._step_reward[0, terms.index(name)] * base.step_dt)
                   for name in ('simple_collision', 'simple_safety', 'simple_fall', 'simple_success')}
        assert abs(rewards['simple_collision'] + 200.) < 1e-4, rewards
        assert rewards['simple_safety'] == rewards['simple_fall'] == rewards['simple_success'] == 0., rewards
        assert float(base.reward_manager._step_reward[1, terms.index('simple_collision')]) == 0.
        statistics = getattr(base, '_navigation_episode_statistics', None)
        count_before = statistics.outcomes['collision'] if statistics is not None else 0
        base._reset_idx(torch.tensor([0], device=base.device))
        assert base._navigation_episode_statistics.outcomes['collision'] == count_before + 1
        assert base.episode_length_buf[0] == 0
        # Clear the artificial signal and exercise another manager computation
        # after reset; cached terminal/contact state must not poison the next episode.
        sensor.data.net_forces_w_history.zero_()
        base.common_step_counter += 1
        base.termination_manager.compute()
        assert not base.termination_manager.get_term('avoidance_collision')[0]
    return dict(complete=True, method='synthetic contact-force injection into real Isaac managers',
                navigation_step_s=base.step_dt, simultaneous_contact_links=2,
                terminal_failure=True, collision_reward=rewards['simple_collision'],
                terminal_safety_reward=rewards['simple_safety'], fall_reward=rewards['simple_fall'],
                success_reward=rewards['simple_success'], classification='Outcome/collision',
                reset_clears_collision=True, physical_collision_trial=False, training_started=False)
