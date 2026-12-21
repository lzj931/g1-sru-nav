#!/usr/bin/env python3
"""在 CPU 上严格加载双摄 Guided SRU，使用合成输入检查循环推理，无需启动 Isaac Sim。"""

import argparse
from pathlib import Path
import sys

import torch
from tensordict import TensorDict
import yaml


class AgentLoader(yaml.SafeLoader):
    """允许 Isaac Lab 保存的维度元组。"""


AgentLoader.add_constructor("tag:yaml.org,2002:python/tuple", yaml.SafeLoader.construct_sequence)


def input_width(state, attention, arm):
    # 注意力输入中的手臂是编码后的特征，换回原始观测，再加双摄图像特征。
    info = state[f"{attention}.info_proj.0.weight"].shape[1]
    encoded, raw = state[f"arm_encoder_{arm}.0.weight"].shape
    return info - encoded + raw + state[f"{attention}.pos_encoding"].numel()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/mixed_stage2/model_9999.pt"))
    args = parser.parse_args()
    root = args.project_root.resolve()
    path = root / args.checkpoint
    learning = root / "external/sru-navigation-learning"
    sys.path[:0] = [str(learning), str(root)]
    import rsl_rl
    from scripts import guided_policy

    if (Path(rsl_rl.__file__).resolve() != (learning / "rsl_rl/__init__.py").resolve()
            or Path(guided_policy.__file__).resolve() != (root / "scripts/guided_policy.py").resolve()):
        raise ImportError("请使用本项目自带的 rsl_rl 和 scripts/guided_policy.py")

    torch.set_num_threads(1)
    torch.manual_seed(60)
    cfg = yaml.load((path.parent / "params/agent.yaml").read_text(encoding="utf-8"), Loader=AgentLoader)
    cfg["policy"].pop("class_name")
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    state = checkpoint["model_state_dict"]
    actor = input_width(state, "attn_image_net", "a")
    # Critic 另外接收高度图与一维时间。
    critic = input_width(state, "attn_critic_image_net", "c") + state["attn_height_net.pos_encoding"].numel() + 1
    if (actor, critic) != (5194, 8329):
        raise ValueError(f"观测维度不匹配：actor={actor}, critic={critic}")
    for key, tensor in state.items():
        if not torch.isfinite(tensor).all():
            raise ValueError(f"权重含有非有限值：{key}")

    obs = TensorDict({"policy": torch.randn(2, actor), "critic": torch.randn(2, critic)}, batch_size=[2])
    model = guided_policy.GuidedActorCriticSRU(obs, cfg["obs_groups"], num_actions=3, **cfg["policy"])
    model.load_state_dict(state, strict=True)
    model.eval()
    with torch.inference_mode():
        for _ in range(2):
            actions, values = model.act_inference(obs), model.evaluate(obs)
            for name, output, width in (("actions", actions, 3), ("values", values, 1)):
                if output.shape != (2, width) or not torch.isfinite(output).all():
                    raise ValueError(f"{name} 输出形状或数值异常：{output}")
    print(f"PASS CPU | iter={checkpoint['iter']} | actor={actor} critic={critic} | strict={len(state)} tensors"
          " | 2 steps | actions=(2, 3) values=(2, 1) finite")


if __name__ == "__main__":
    main()
