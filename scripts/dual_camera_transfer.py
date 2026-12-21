"""Strict single-camera SRU parameter transfer; never restores optimizer or sampler."""
from pathlib import Path
import torch
import yaml

POSITION_BUFFERS = {'attn_image_net.pos_encoding','attn_critic_image_net.pos_encoding'}


def checkpoint_uses_dual_camera(checkpoint):
    if checkpoint is None:
        return False
    path=Path(checkpoint).parent/'params/env.yaml'
    if not path.is_file():
        return False
    config=yaml.load(path.read_text(),Loader=yaml.BaseLoader)
    metadata=config.get('navigation_dual_camera',{}) or {}
    return str(metadata.get('enabled','false')).lower()=='true'


def load_dual_camera_weights(policy, checkpoint_path):
    if (policy.num_cameras != 2 or policy.num_actor_obs != 5133 or policy.num_critic_obs != 8289
            or policy.actor_obs_normalization or policy.critic_obs_normalization):
        raise ValueError('Expected unnormalized dual-camera G1 actor5133/critic8289.')
    checkpoint=torch.load(checkpoint_path,map_location='cpu',weights_only=False)
    source=dict(checkpoint['model_state_dict'])
    target=policy.state_dict()
    if 'std' in source and 'log_std' in target and 'log_std' not in source:
        source['log_std']=source.pop('std').clamp_min(1e-7).log()
    if set(source)!=set(target):
        raise ValueError('Source/target state keys differ; refusing partial dual-camera transfer.')
    cameras=int(source['attn_image_net.pos_encoding'].shape[2])
    if cameras not in (1,2):
        raise ValueError('Source must be a one- or two-camera SRU checkpoint.')
    if int(source['attn_critic_image_net.pos_encoding'].shape[2]) != cameras:
        raise ValueError('Source actor/critic camera counts disagree.')
    converted={}
    regenerated=[]
    for name,expected in target.items():
        value=source[name]
        if name in POSITION_BUFFERS and cameras==1:
            if value.shape!=expected[:,:,:1].shape or not torch.equal(value,expected[:,:,:1].cpu()):
                raise ValueError('Source positional encoding is incompatible with the current head-camera branch.')
            value=expected
            regenerated.append(name)
        if value.shape!=expected.shape:
            raise ValueError(f'Unmapped state shape change: {name}: {tuple(value.shape)} -> {tuple(expected.shape)}')
        if not torch.isfinite(value).all():
            raise ValueError('Non-finite checkpoint tensor: '+name)
        converted[name]=value
    policy.load_state_dict(converted,strict=True)
    return {'mode':'single_to_dual' if cameras==1 else 'dual_model_only',
            'source_checkpoint':str(checkpoint_path),'source_iteration':int(checkpoint.get('iter',-1)),
            'source_camera_count':cameras,'target_camera_count':2,'actor_dimension':5133,'critic_dimension':8289,
            'regenerated_position_buffers':regenerated,'all_learned_parameters_reused':True,
            'optimizer_resumed':False,'navigation_iteration':0}
