"""Real exported model and the history contract used by the action adapter."""
import hashlib
import importlib.util
import json
from pathlib import Path
import unittest
import zipfile
import torch

ROOT=Path(__file__).resolve().parents[1]
POLICY=ROOT/'isaaclab_nav_task/navigation/assets/data/Policies/locomotion/g1/policy_dd_gait.pt'
spec=importlib.util.spec_from_file_location('dd_history_test',ROOT/'isaaclab_nav_task/navigation/mdp/navigation/actions/dd_gait_observations.py')
history=importlib.util.module_from_spec(spec);spec.loader.exec_module(history)


class DDGaitTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.manifest=json.loads(POLICY.with_suffix('.json').read_text())
        cls.model=torch.jit.load(str(POLICY),map_location='cpu')

    def test_artifact_and_embedded_source_configuration_hashes(self):
        self.assertEqual(hashlib.sha256(POLICY.read_bytes()).hexdigest(),self.manifest['export_sha256'])
        with zipfile.ZipFile(POLICY) as archive:
            for name,key in [('source_env.yaml','env_config_sha256'),('source_agent.yaml','agent_config_sha256')]:
                data=archive.read('policy_dd_gait.pt/extra/'+name)
                self.assertEqual(hashlib.sha256(data).hexdigest(),self.manifest['source'][key])
        self.assertEqual(tuple(self.manifest['contract']['joint_order']),history.DD_GAIT_JOINT_NAMES)

    def test_real_frozen_model_shapes_repeatability_and_batch_independence(self):
        self.assertFalse(self.model.training)
        self.assertEqual(sum(p.numel() for p in self.model.parameters()),363820)
        self.assertFalse(any(p.requires_grad for p in self.model.parameters()))
        before={k:v.clone() for k,v in self.model.named_parameters()}
        with torch.inference_mode():
            for n in (1,4,32):
                obs=torch.randn(n,980)*.1
                result=self.model(obs)
                self.assertEqual(tuple(result.shape),(n,29));self.assertTrue(torch.isfinite(result).all())
                self.assertTrue(torch.equal(result,self.model(obs)))
                torch.testing.assert_close(result[:1],self.model(obs[:1]),atol=1e-5,rtol=1e-5)
        self.assertTrue(all(torch.equal(before[k],v) for k,v in self.model.named_parameters()))

    def test_history_initialization_order_and_latest_raw_action(self):
        h=history.DDGaitObservationHistory(2,'cpu');cmd=torch.tensor([[.2,0,0],[.2,0,0]])
        frame=torch.zeros(2,96);frame[:,67:96]=140.
        first=h.append(frame,cmd).reshape(2,10,98).clone()
        self.assertTrue(torch.equal(first,first[:,:1].expand_as(first)))
        self.assertTrue((first[:,:,67:96]==100).all())
        frame[:,0]=.7
        second=h.append(frame,cmd).reshape(2,10,98)
        torch.testing.assert_close(second[:,:-1],first[:,1:])
        torch.testing.assert_close(second[:,-1,0],torch.full((2,),.7))

    def test_subset_reset_and_standing_phase(self):
        h=history.DDGaitObservationHistory(2,'cpu');cmd=torch.tensor([[.2,0,0],[.2,0,0]])
        frame=torch.zeros(2,96)
        h.append(frame,cmd);h.append(frame,cmd)
        untouched=h.frames[1].clone();h.reset(torch.tensor([0]))
        self.assertFalse(h.initialized[0]);self.assertTrue(h.initialized[1])
        torch.testing.assert_close(h.frames[1],untouched)
        cmd.zero_();out=h.append(frame,cmd).reshape(2,10,98)
        torch.testing.assert_close(out[:,-1,-2:],torch.tensor([[0.,1.],[0.,1.]]))
        self.assertTrue((h.phase_steps==1).all())

    def test_invalid_frequency_and_observation_width_are_rejected(self):
        with self.assertRaises(ValueError):history.DDGaitObservationHistory(2,'cpu',.01)
        h=history.DDGaitObservationHistory(2,'cpu')
        with self.assertRaises(ValueError):h.append(torch.zeros(2,98),torch.zeros(2,3))


if __name__=='__main__':unittest.main(verbosity=2)
