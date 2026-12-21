"""CPU-only checks of the paired evaluator, without loading Isaac Sim."""
import importlib.util
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import numpy as np
import torch


path = Path(__file__).resolve().parents[1] / 'scripts/eval_arm_sweep.py'
spec = importlib.util.spec_from_file_location('paired_arm_eval', path)
ev = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ev)


class PairedEvaluationTests(unittest.TestCase):
    def test_pushes_are_exogenous_and_preserve_other_world_components(self):
        schedule = ev.make_pushes(60, 3)
        np.testing.assert_array_equal(schedule, ev.make_pushes(60, 3))
        self.assertLessEqual(abs(schedule).max(), .5)
        vel = torch.arange(18).float().reshape(3, 6)
        def write(value, env_ids):
            vel[env_ids] = value
        robot = NS(data=NS(root_vel_w=vel), write_root_velocity_to_sim=write)
        env = NS(_paired_pushes=torch.tensor(schedule), _paired_push_count=0,
                 scene={'robot': robot}, cfg=NS(seed=60))
        for i in range(30):
            env.common_step_counter = i + 1
            before = vel.clone()
            ev.fixed_push(env, None, {})
            torch.testing.assert_close(vel[:, 2:], before[:, 2:])
            torch.testing.assert_close(vel[:, :2] - before[:, :2], env._paired_pushes[i])
        with self.assertRaises(RuntimeError):
            ev.fixed_push(env, None, {})

    def test_different_joint_states_fail_closed(self):
        a = dict(joint_pos=np.zeros((1, 29)))
        b = dict(joint_pos=a['joint_pos'].copy())
        b['joint_pos'][0, 15] += .1
        with self.assertRaisesRegex(ValueError, 'joint_pos'):
            ev.check_pairs(a, b)

    def test_reject_incomplete_or_duplicate_results_and_keep_slow_timeouts(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'arm_episodes.jsonl'
            line = json.dumps(dict(env_id=0, episode_index=0, outcome='timeout', duration_s=120.)) + '\n'
            path.write_text(line)
            with self.assertRaisesRegex(ValueError, 'Incomplete'):
                ev.read_first(path, 2)
            self.assertEqual(ev.read_first(path, 1)[0]['duration_s'], 120.)
            path.write_text(line * 2)
            with self.assertRaisesRegex(ValueError, 'duplicate'):
                ev.read_first(path, 1)

    def test_paired_changes_include_new_failures_and_success_only_duration(self):
        def row(i, name, t):
            return dict(env_id=i, outcome=name, duration_s=t, upper_contact=name == 'collision',
                        arm_event=dict(first_side='left', first_segment='elbow', pre_contact=[]))
        old = [row(0, 'collision', 5), row(1, 'collision', 8), row(2, 'success', 40), row(3, 'success', 60)]
        new = [row(0, 'success', 50), row(1, 'timeout', 120), row(2, 'collision', 15), row(3, 'success', 65)]
        result = ev.paired_summary(old, new)
        self.assertEqual(result['sweep']['timeout_rate'], .25)
        self.assertEqual(result['mean_arrival_delta_s_both_arrived'], 5)
        self.assertEqual(result['paired']['upper_contact']['baseline_only_env_ids'], [0, 1])
        self.assertEqual(result['paired']['upper_contact']['sweep_only_env_ids'], [2])
        self.assertEqual(result['paired']['upper_contact']['delta_pp'], -25)
        self.assertEqual(result['paired']['success']['delta_pp'], 0)

    def test_upper_contact_uses_decision_before_reset_and_separates_an_empty_cloud(self):
        rows = [dict(env_id=i, upper_contact=True, arm_event=dict(first_step=2)) for i in range(3)]
        data = dict(active=np.ones((3, 2), bool), valid=np.ones((3, 2), bool),
                    choice=np.array([[0, 3], [0, 0], [0, 5]]), override=np.zeros((3, 2), bool),
                    no_safe_candidate=np.array([[False, True], [False, False], [False, False]]),
                    observed_points=np.array([[0, 45], [1, 0], [2, 3]]),
                    predicted_command=np.zeros((3, 2, 3)), clearance_m=np.ones((3, 2, 6)))
        report = ev.contact_decisions(rows, data)
        assert report['counts'] == dict(no_safe_candidate=1, empty_obstacle_cloud=1, predicted_safe_motion=1)
        assert report['events'][1]['chosen_clearance_m'] is None
        assert report['events'][2]['last_choices'] == ['policy', 'right']

    def test_guard_pair_keeps_sweep_in_both_workers_and_reports_braking_per_side(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = NS(output=Path(tmp) / 'pair', checkpoint=path, seed=60, num_envs=1,
                      device='cpu', compare_guard=True, spread4_layout='mixed')
            workers = []

            def worker(cmd, **kwargs):
                self.assertIn('--compare_guard', cmd)
                self.assertEqual(cmd[cmd.index('--spread4_layout') + 1], 'mixed')
                name = cmd[cmd.index('--worker') + 1]
                workers.append(name)
                folder = args.output / name
                folder.mkdir()
                np.savez(folder / 'starts.npz', start=np.zeros((1, 3)))
                braking = name == 'guard'
                row = dict(env_id=0, episode_index=0, upper_contact=False,
                           outcome='timeout' if braking else 'success', duration_s=120 if braking else 30)
                (folder / 'arm_episodes.jsonl').write_text(json.dumps(row) + '\n')
                active = np.ones((1, 5), dtype=bool)
                np.savez(folder / 'decisions.npz', active=active, valid=active, blocked=active & braking,
                         choice=active * (3 if braking else 0), replan_requested=~active, replanned=~active)

            with patch.object(ev.subprocess, 'run', side_effect=worker), patch.object(ev, 'digest', return_value='abc'):
                ev.run_pair(args)
            self.assertEqual(workers, ['sweep', 'guard'])
            report = json.loads((args.output / 'paired_summary.json').read_text())
            self.assertEqual(report['layout'], 'mixed')
            self.assertEqual(report['paired']['success']['sweep_only_env_ids'], [0])
            self.assertEqual(report['paired']['timeout']['guard_only_env_ids'], [0])
            self.assertEqual(report['paired']['success']['delta_pp'], -100)
            self.assertEqual(report['sweep_decisions']['episodes_braking_5_consecutive_steps'], 0)
            self.assertEqual(report['guard_decisions']['episodes_braking_5_consecutive_steps'], 1)
            self.assertIn('guard minus sweep', report['definition'])

    def test_clips_decisions_at_first_ending(self):
        active = np.array([[True, True, False], [True, False, False]])
        data = dict(active=active, valid=active, blocked=~active, choice=np.array([[0, 5, 2], [4, 3, 3]]),
                    replan_requested=~active, replanned=~active)
        result = ev.decision_summary(data)
        self.assertEqual(result['active_steps'], 3)
        self.assertEqual(result['counts']['brake'], 0)
        self.assertEqual(result['counts']['right'], 1)
        self.assertEqual(result['replans'], 0)


if __name__ == '__main__':
    unittest.main()
