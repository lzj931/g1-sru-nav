"""Arm NAV contracts, neutral warm starts and learnable new paths (CPU)."""
import ast
import hashlib
import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace as NS, ModuleType
import copy
import math
import os
import pytest
import torch
import yaml
from tensordict import TensorDict

ROOT=Path(__file__).resolve().parents[1]
REAL=ROOT
sys.path.insert(0,str(REAL/'external/sru-navigation-learning'))
torch.set_num_threads(2)

def load(rel,name):
    spec=importlib.util.spec_from_file_location(name,ROOT/rel)
    module=importlib.util.module_from_spec(spec);sys.modules[name]=module;spec.loader.exec_module(module)
    return module

arm=load('isaaclab_nav_task/navigation/mdp/navigation/arm_observations.py','arm_obs_unit')
profile=load('isaaclab_nav_task/navigation/config/g1/arm_observation_profile.py','arm_profile_unit')
transfer=load('scripts/arm_state_transfer.py','arm_transfer_unit')
net=load('external/sru-navigation-learning/rsl_rl/modules/actor_critic_sru.py','arm_network_unit')

@pytest.fixture(autouse=True)
def import_contracts(monkeypatch):
    monkeypatch.setitem(sys.modules,'isaaclab_nav_task.navigation.mdp.navigation.arm_observations',arm)
    monkeypatch.setitem(sys.modules,'isaaclab_nav_task.navigation.config.g1.arm_observation_profile',profile)

def make_policy(arms=False,**kwargs):
    obs=TensorDict({'policy':torch.zeros(2,5173 if arms else 5133),'critic':torch.zeros(2,8329 if arms else 8289)},batch_size=[2])
    cfg=dict(actor_hidden_dims=[16,8],critic_hidden_dims=[16,8],rnn_hidden_dim=16,num_cameras=2,
             dropout=0.,arm_state_dim=40 if arms else 0,arm_embed_dim=64)
    cfg.update(kwargs)
    return net.ActorCriticSRU(obs,{'policy':['policy'],'critic':['critic']},3,**cfg)

def save_checkpoint(tmp_path,policy,arms=False):
    path=tmp_path/'model_4500.pt';torch.save({'model_state_dict':policy.state_dict(),'iter':4500},path)
    if arms:
        (tmp_path/'params').mkdir(exist_ok=True)
        (tmp_path/'params/env.yaml').write_text(yaml.safe_dump({'navigation_arm_observations':arm.arm_observation_contract()}))
    return path

def add_arms(obs,values=None):
    if values is None:values=torch.randn(*obs['policy'].shape[:-1],40)
    return TensorDict({k:torch.cat((obs[k][...,:n],values,obs[k][...,n:]),-1)
                       for k,n in [('policy',13),('critic',32)]},batch_size=obs.batch_size)

def test_feature_contract_dimensions_and_values():
    q=torch.arange(14,dtype=torch.float32)[None]/10;qd=torch.ones(1,14)*2;root=torch.tensor([[10.,20.,.8]])
    local=torch.tensor([[[.1,.2,.3],[.4,.5,.6],[.1,-.2,.3],[.4,-.5,.6]]])
    actual=arm.arm_state_from_measurements(q,qd,local+root[:,None],root,torch.tensor([[1.,0,0,0]]))
    assert actual.shape==(1,40)
    torch.testing.assert_close(actual[:,:14],q);torch.testing.assert_close(actual[:,14:28],qd/10)
    torch.testing.assert_close(actual[:,28:],local.flatten(1),atol=2e-6,rtol=1e-5)

@pytest.mark.parametrize('angle',[math.pi/2,-math.pi/3,math.pi])
def test_world_transform_invariance(angle):
    q=torch.randn(2,14);qd=torch.randn(2,14);local=torch.randn(2,4,3);root=torch.randn(2,3)
    identity=torch.tensor([[1.,0,0,0]]).expand(2,-1)
    original=arm.arm_state_from_measurements(q,qd,local+root[:,None],root,identity)
    c,s=math.cos(angle),math.sin(angle);rotation=torch.tensor([[c,-s,0],[s,c,0],[0,0,1.]])
    rotated=torch.einsum('ij,bnj->bni',rotation,local);root2=torch.randn(2,3)*100
    quat=torch.tensor([[math.cos(angle/2),0,0,math.sin(angle/2)]]).expand(2,-1)
    result=arm.arm_state_from_measurements(q,qd,rotated+root2[:,None],root2,quat)
    torch.testing.assert_close(result,original,atol=2e-5,rtol=2e-5)

@pytest.mark.parametrize('bad',['quaternion','nan','shape'])
def test_invalid_state_fails_explicitly(bad):
    q=torch.zeros(1,14);qd=q.clone();links=torch.zeros(1,4,3);root=torch.zeros(1,3);quat=torch.tensor([[1.,0,0,0]])
    if bad=='quaternion':quat.zero_()
    if bad=='nan':links[0,0,0]=float('nan')
    if bad=='shape':q=q[:,:13]
    with pytest.raises(ValueError):arm.arm_state_from_measurements(q,qd,links,root,quat)

def fake_robot():
    joints=list(reversed(arm.ARM_JOINT_NAMES))+['waist_yaw_joint'];links=list(reversed(arm.ARM_LINK_NAMES))+['pelvis']
    data=NS(joint_pos=torch.zeros(2,len(joints)),default_joint_pos=torch.zeros(2,len(joints)),
            joint_vel=torch.zeros(2,len(joints)),body_link_pos_w=torch.randn(2,len(links),3),
            root_link_pos_w=torch.zeros(2,3),root_link_quat_w=torch.tensor([[1.,0,0,0]]).expand(2,-1).clone())
    return NS(joint_names=joints,body_names=links,data=data)

def test_names_are_ordered_and_observation_is_read_only():
    robot=fake_robot();env=NS(scene={'robot':robot})
    for i,name in enumerate(arm.ARM_JOINT_NAMES):robot.data.joint_pos[:,robot.joint_names.index(name)]=i*.1
    before={k:v.clone() for k,v in vars(robot.data).items()};observed=arm.navigation_arm_state(env)
    torch.testing.assert_close(observed[:,:14],torch.arange(14)[None].expand(2,-1)*.1)
    for k,v in before.items():assert torch.equal(v,getattr(robot.data,k)),k
    robot.data.joint_pos[:,robot.joint_names.index('left_elbow_joint')]+=.2
    assert not torch.equal(observed,arm.navigation_arm_state(env))

def test_missing_arm_link_is_not_silently_ignored():
    robot=fake_robot();robot.body_names.remove('left_elbow_link')
    with pytest.raises(ValueError,match='left_elbow_link'):arm.navigation_arm_state(NS(scene={'robot':robot}))

def test_observation_term_precedes_image_and_critic_time():
    tree=ast.parse((ROOT/'isaaclab_nav_task/navigation/navigation_env_cfg.py').read_text())
    for name in ['PolicyCfg','CriticCfg']:
        node=next(n for n in ast.walk(tree) if isinstance(n,ast.ClassDef) and n.name==name)
        fields=[n.targets[0].id for n in node.body if isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Name)]
        assert fields.index('arm_state')<fields.index('depth_image')
        if name=='CriticCfg':assert fields.index('arm_state')<fields.index('time_normalized')

def test_profile_preserves_low_level_and_sets_both_observations(monkeypatch):
    managers=ModuleType('isaaclab.managers');managers.ObservationTermCfg=lambda **kw:NS(**kw)
    monkeypatch.setitem(sys.modules,'isaaclab.managers',managers)
    env=NS(navigation_dual_camera={'enabled':True},use_low_level_depth_latent=False,
           actions=NS(velocity_command=NS(locomotion_profile='dd_gait',low_level_policy_file='unchanged')),
           observations=NS(policy=NS(arm_state=None),critic=NS(arm_state=None),low_level_policy=NS(joint_pos='unchanged')))
    agent=NS(policy=NS());before=copy.deepcopy((env.actions,env.observations.low_level_policy))
    profile.apply_arm_observation_profile(env,agent)
    assert vars(env.actions.velocity_command)==vars(before[0].velocity_command)
    assert vars(env.observations.low_level_policy)==vars(before[1])
    assert env.observations.policy.arm_state.func is arm.navigation_arm_state
    assert env.observations.critic.arm_state.func is arm.navigation_arm_state
    assert agent.policy.arm_state_dim==40 and agent.policy.arm_embed_dim==64
    assert env.navigation_dual_camera['actor_dimension']==5173

def test_legacy_checkpoint_retains_old_observations(tmp_path):
    assert not profile.checkpoint_uses_arm_observations(tmp_path/'model_0.pt')
    (tmp_path/'params').mkdir();(tmp_path/'params/env.yaml').write_text('navigation_dual_camera: {enabled: true}\n')
    assert not profile.checkpoint_uses_arm_observations(tmp_path/'model_0.pt')

def test_arm_checkpoint_contract_validates_order_and_version(tmp_path):
    (tmp_path/'params').mkdir();p=tmp_path/'params/env.yaml';d=arm.arm_observation_contract()
    p.write_text(yaml.safe_dump({'navigation_arm_observations':d}))
    assert profile.checkpoint_uses_arm_observations(tmp_path/'model_0.pt')
    d['joint_names'].reverse();p.write_text(yaml.safe_dump({'navigation_arm_observations':d}))
    with pytest.raises(ValueError,match='order'):profile.checkpoint_uses_arm_observations(tmp_path/'model_0.pt')
    d['version']=2;p.write_text(yaml.safe_dump({'navigation_arm_observations':d}))
    with pytest.raises(ValueError,match='Unsupported'):profile.checkpoint_uses_arm_observations(tmp_path/'model_0.pt')

def test_warmstart_multistep_actor_critic_and_hidden_state_equivalence(tmp_path):
    old=make_policy().eval();new=make_policy(True).eval();path=save_checkpoint(tmp_path,old)
    before=hashlib.sha256(path.read_bytes()).hexdigest();info=transfer.load_arm_aware_weights(new,path)
    assert info['arm_initially_neutral'] and len(info['expanded_tensors'])==7
    with torch.no_grad():
        for _ in range(8):
            obs=TensorDict({'policy':torch.randn(2,5133)*.1,'critic':torch.randn(2,8289)*.1},batch_size=[2]);observed=add_arms(obs)
            torch.testing.assert_close(old.act_inference(obs),new.act_inference(observed),atol=2e-6,rtol=2e-5)
            torch.testing.assert_close(old.evaluate(obs),new.evaluate(observed),atol=2e-6,rtol=2e-5)
            for ma,mb in [(old.memory_a,new.memory_a),(old.memory_c,new.memory_c)]:
                for a,b in zip(ma.hidden_states,mb.hidden_states):torch.testing.assert_close(a,b,atol=2e-6,rtol=2e-5)
    assert hashlib.sha256(path.read_bytes()).hexdigest()==before

def test_sru_expansion_preserves_hidden_columns(tmp_path):
    old=make_policy();new=make_policy(True);transfer.load_arm_aware_weights(new,save_checkpoint(tmp_path,old))
    for side in ['a','c']:
        a=getattr(old,'memory_'+side).rnn.cells[0];b=getattr(new,'memory_'+side).rnn.cells[0];cut=a.input_size
        assert torch.equal(a.linear_all.weight[:,:cut],b.linear_all.weight[:,:cut])
        assert torch.count_nonzero(b.linear_all.weight[:,cut:cut+64])==0
        assert torch.equal(a.linear_all.weight[:,cut:],b.linear_all.weight[:,cut+64:])

def test_new_arm_path_learns_instead_of_staying_dead(tmp_path):
    old=make_policy();new=make_policy(True);transfer.load_arm_aware_weights(new,save_checkpoint(tmp_path,old))
    optim=torch.optim.Adam(new.parameters(),lr=.002);arm_gradient=0.
    for step in range(3):
        new.reset();optim.zero_grad()
        obs=TensorDict({'policy':torch.randn(2,5173)*.1,'critic':torch.randn(2,8329)*.1},batch_size=[2])
        actions=new.act_inference(obs);value=new.evaluate(obs)
        ((actions-1).square().mean()+(value+1).square().mean()).backward()
        assert new.memory_a.rnn.cells[0].linear_all.weight.grad is not None
        if step>0:arm_gradient=max(arm_gradient,sum(float(p.grad.abs().sum()) for p in new.arm_encoder_a.parameters() if p.grad is not None))
        optim.step()
    assert arm_gradient>0
    new.eval();new.reset();x=torch.randn(2,5173)*.1;y=x.clone();y[:,13:53]+=.5
    with torch.no_grad():a=new.act_inference(x);new.reset();b=new.act_inference(y)
    assert (a-b).abs().max()>1e-8

def test_recurrent_training_batch_supports_new_encoder():
    new=make_policy(True);h=(torch.zeros(1,2,16),torch.zeros(1,2,16));mask=torch.ones(3,2,dtype=torch.bool)
    a=new.act_inference(torch.randn(3,2,5173),masks=mask,hidden_state=h)
    v=new.evaluate(torch.randn(3,2,8329),masks=mask,hidden_state=h)
    (a.square().mean()+v.square().mean()).backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in new.arm_encoder_a.parameters())
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in new.arm_encoder_c.parameters())

def test_existing_arm_checkpoint_loads_exactly(tmp_path):
    # Use a valid saved noise level. Loading clamps fresh 1.0 to the 0.8 cap.
    a=make_policy(True,init_noise_std=0.6);b=make_policy(True);metadata=transfer.load_arm_aware_weights(b,save_checkpoint(tmp_path,a,True))
    assert metadata['mode']=='arm40_model_only' and not metadata['arm_initially_neutral']
    assert all(torch.equal(v,b.state_dict()[k]) for k,v in a.state_dict().items())

def test_unmapped_checkpoint_changes_are_rejected(tmp_path):
    old=make_policy();path=save_checkpoint(tmp_path,old);d=torch.load(path,weights_only=False)
    d['model_state_dict']['actor.0.weight']=torch.zeros(1,1);torch.save(d,path)
    with pytest.raises(ValueError,match='Unmapped'):transfer.load_arm_aware_weights(make_policy(True),path)

def test_arm_export_is_explicitly_blocked_until_adapter_exists(tmp_path):
    new=make_policy(True)
    with pytest.raises(NotImplementedError,match='arm-compatible'):new.export_jit(str(tmp_path))
    with pytest.raises(NotImplementedError,match='arm-compatible'):new.export_onnx(str(tmp_path))

@pytest.mark.skipif(not os.getenv('SRU_ARM_REAL_CHECKPOINT'),reason='Set explicit real checkpoint for full-size equivalence')
def test_real_checkpoint_neutral_migration(tmp_path):
    source=Path(os.environ['SRU_ARM_REAL_CHECKPOINT']);cfg=yaml.load((source.parent/'params/agent.yaml').read_text(),Loader=yaml.FullLoader)
    kw=dict(cfg['policy']);kw.pop('class_name');old=make_policy(False,**kw).eval();new=make_policy(True,**kw).eval()
    state=torch.load(source,map_location='cpu',weights_only=False)['model_state_dict'];old.load_state_dict(state,strict=True)
    transfer.load_arm_aware_weights(new,source);del state;maximum=0.
    with torch.no_grad():
        for _ in range(8):
            obs=TensorDict({'policy':torch.randn(2,5133)*.1,'critic':torch.randn(2,8289)*.1},batch_size=[2]);x=add_arms(obs)
            a,b=old.act_inference(obs),new.act_inference(x);maximum=max(maximum,float((a-b).abs().max()))
            torch.testing.assert_close(a,b,atol=3e-6,rtol=3e-5)
            torch.testing.assert_close(old.evaluate(obs),new.evaluate(x),atol=3e-6,rtol=3e-5)
    print('REAL_CHECKPOINT_MAX_ACTION_ERROR',maximum)


def test_parameter_groups_include_the_new_arm_encoders():
    model=make_policy(True)
    actor_ids={id(p) for p in model.get_actor_parameters()}
    critic_ids={id(p) for p in model.get_critic_parameters()}
    assert all(id(p) in actor_ids for p in model.arm_encoder_a.parameters())
    assert all(id(p) in critic_ids for p in model.arm_encoder_c.parameters())
