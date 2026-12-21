"""Resolve real training defaults without importing or starting Isaac."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace
import unittest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('g1_defaults_test', ROOT / 'scripts/g1_training_defaults.py')
defaults = importlib.util.module_from_spec(spec)
spec.loader.exec_module(defaults)


def arguments(**overrides):
    values = dict(task='Isaac-Nav-PPO-G1-v0', terrain=None, g1_locomotion=None,
        loco_latent='off', enable_cameras=False, num_envs=None, max_iterations=None,
        save_interval=None, seed=None, run_name=None, checkpoint=None,
        from_scratch=False, resume=False, load_run=None, transfer_without_loco_latent=False,
        load_model_only=False, learning_rate=None, min_learning_rate=None)
    values.update(overrides)
    return SimpleNamespace(**values)


class G1TrainingDefaultsTests(unittest.TestCase):
    def test_current_g1_uses_seven_rewards_with_fresh_optimizer_and_sru_lr(self):
        for budget in (None, 0, -1):
            with self.assertRaises(ValueError):
                defaults.apply_g1_training_defaults(arguments(max_iterations=budget),ROOT)
        preflight=defaults.apply_g1_training_defaults(arguments(preflight_only=True),ROOT)
        self.assertIsNone(preflight.max_iterations)
        args=defaults.apply_g1_training_defaults(arguments(max_iterations=3000),ROOT)
        self.assertEqual(args.terrain,'room_avoidance_simple7')
        self.assertEqual(args.g1_locomotion,'dd_gait')
        self.assertTrue(args.enable_cameras and args.from_scratch)
        self.assertIsNone(args.checkpoint);self.assertFalse(args.load_model_only)
        self.assertEqual((args.num_envs,args.max_iterations,args.save_interval,args.seed),(2048,3000,100,60))
        self.assertIsNone(args.learning_rate);self.assertIsNone(args.min_learning_rate)

    def test_explicit_budget_and_numeric_overrides_are_preserved(self):
        args=arguments(num_envs=16,max_iterations=700,save_interval=50,seed=12,
            run_name='chosen',learning_rate=1e-4,min_learning_rate=1e-6)
        defaults.apply_g1_training_defaults(args,ROOT)
        self.assertEqual((args.num_envs,args.max_iterations,args.save_interval,args.seed),(16,700,50,12))
        self.assertEqual(args.run_name,'chosen');self.assertIsNone(args.checkpoint)
        self.assertEqual((args.learning_rate,args.min_learning_rate),(1e-4,1e-6))
        self.assertTrue(args.from_scratch);self.assertFalse(args.load_model_only)

    def test_scratch_does_not_inject_checkpoint_or_optimizer_load(self):
        args=defaults.apply_g1_training_defaults(arguments(from_scratch=True,max_iterations=3000),ROOT)
        self.assertIsNone(args.checkpoint);self.assertFalse(args.load_model_only)

    def test_current_scratch_rejects_all_navigation_weight_loading(self):
        for override in (dict(checkpoint='/tmp/model_2999.pt'),dict(resume=True),
                         dict(load_run='chosen_run'),dict(load_model_only=True),
                         dict(transfer_without_loco_latent=True)):
            with self.assertRaisesRegex(ValueError, "from_scratch"):
                defaults.apply_g1_training_defaults(arguments(from_scratch=True,max_iterations=3000,**override),ROOT)

    def test_explicit_historical_profiles_keep_their_defaults(self):
        for terrain in ('legacy','mixed_rough','room_avoidance_lowstep_focus'):
            args=defaults.apply_g1_training_defaults(arguments(terrain=terrain),ROOT)
            self.assertEqual(args.terrain,terrain);self.assertEqual(args.g1_locomotion,'legacy')
            self.assertIsNone(args.checkpoint);self.assertIsNone(args.num_envs)
            self.assertFalse(args.load_model_only)

    def test_other_task_defaults_are_unchanged(self):
        args=defaults.apply_g1_training_defaults(arguments(task='Isaac-Nav-PPO-B2W-v0'),ROOT)
        self.assertEqual(args.terrain,'legacy');self.assertEqual(args.g1_locomotion,'legacy')
        self.assertIsNone(args.max_iterations)

    def test_current_contract_rejects_other_actor_or_locomotion(self):
        for override in (dict(loco_latent='on'),dict(g1_locomotion='legacy'),dict(g1_locomotion='waist')):
            with self.assertRaises(ValueError):defaults.apply_g1_training_defaults(arguments(max_iterations=3000,**override),ROOT)


if __name__=='__main__':unittest.main(verbosity=2)
