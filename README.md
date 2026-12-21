# G1 双相机 SRU 导航

面向宇树 G1 的 Isaac Lab 仿真项目。高层策略利用头部、腰部深度图、手臂状态和全局路径引导，输出机身速度指令。双臂扫掠预测用于在执行前检查候选速度。冻结的 DD gait 负责行走。

本仓库包含 Stage 2 混合场景训练、回放、模型自检、场景源文件和预计算网格，以及最终高层策略 [model_9999.pt](checkpoints/mixed_stage2/model_9999.pt)。同目录的 [环境配置](checkpoints/mixed_stage2/params/env.yaml) 和 [训练配置](checkpoints/mixed_stage2/params/agent.yaml) 用于还原该版本，请一并保留。

![28 × 18 米混合场景俯视图，左侧出生，右侧到达](docs/mixed.png)

## 1. 准备环境

在已安装 Isaac Sim 和 Isaac Lab 的 Python 3.11 环境中执行。以下是训练机使用的主要版本，建议在独立环境安装，避免与其他项目的 RSL-RL 冲突。

| 组件 | 版本 |
| --- | --- |
| Isaac Sim / Isaac Lab / isaaclab_rl | 5.1.0.0 / 2.3.2.post1 / 0.4.7 |
| PyTorch / torchvision | 2.7.0+cu128 / 0.22.0+cu128 |
| NumPy / SciPy / trimesh | 1.26.0 / 1.15.3 / 4.5.1 |
| Gymnasium / TensorDict | 1.2.0 / 0.12.3 |
| rsl-rl-lib | 3.1.2+sru.1，源码随仓库提供 |

```bash
git clone https://github.com/lzj931/g1-sru-nav.git
cd g1-sru-nav
python -m pip install -e ./external/sru-navigation-learning
python -m pip install -e . scipy==1.15.3 trimesh==4.5.1 tensordict==0.12.3 pyyaml pytest
export PYTHONPATH="$PWD:$PWD/external/sru-navigation-learning${PYTHONPATH:+:$PYTHONPATH}"
```

下文命令都从仓库根目录执行。若本机已有名为 `sru-nav-2573` 的 Conda 环境，每次新开终端也可以运行以下命令。脚本会清理 ROS 路径并将当前项目加入 Python 搜索路径。Conda 安装位置默认为 `$HOME/miniconda3`，可事先设置 `SRU_CONDA_ROOT`。

```bash
source env/common.sh
_sru_activate_environment sru-nav-2573
```

## 2. 验证下载和策略

```bash
sha256sum -c checkpoints/SHA256SUMS
python scripts/g1_flat_locomotion.py
python scripts/verify_checkpoint.py
python -m pytest -q tests external/sru-navigation-learning/tests
```

运控检查应显示 `ready: true`。导航自检在 CPU 上严格加载 110 个张量，用两步合成输入检查三维动作与一维价值是否均为有限值。预期可以看到 `iter=9999 | actor=5194 critic=8329`。旧版无手臂策略迁移测试需要另行提供历史权重，默认跳过。以上检查不运行 Isaac Sim，也不测量导航成功率。

## 3. 回放已训练模型

在有图形界面的机器上运行以下命令。回放从检查点和相邻的 `params/` 读取双摄、手臂、引导、双臂制动与路径恢复设置。

```bash
python scripts/play_simple7_spread4.py \
  --task Isaac-Nav-PPO-G1-Play-v0 \
  --terrain room_avoidance_simple7 --spread4_layout mixed \
  --g1_locomotion dd_gait --loco_latent off \
  --simple7_relaxed --goal_yaw_probability 0 \
  --enable_cameras --num_envs 1 --seed 61 \
  --checkpoint "$PWD/checkpoints/mixed_stage2/model_9999.pt"
```

## 4. 从零训练高层导航

以下命令随机初始化高层策略，复用冻结行走控制器及预训练视觉编码器。训练入口选择大房间。直接运行 `scripts/train.py` 的地图默认值不同。

```bash
python scripts/train_simple7_spread4.py \
  --task Isaac-Nav-PPO-G1-v0 --terrain room_avoidance_simple7 \
  --spread4_stage 2 --spread4_layout mixed \
  --g1_locomotion dd_gait --loco_latent off \
  --simple7_relaxed --dual_camera --arm_observations \
  --guided_nav --arm_guard --path_recovery \
  --from_scratch --goal_yaw_probability 0 \
  --headless --enable_cameras --seed 60 --num_envs 1024 \
  --max_iterations 10000 --save_interval 100 \
  --learning_rate 1e-3 --min_learning_rate 1e-5 \
  --min_action_noise_std 0.05 --max_action_noise_std 0.6 \
  --run_name spread4e_mixed_stage2_guard_recovery_scratch
```

启动时确认输出含 `safety stage=2`、`layout=mixed` 和 `Fresh NAV initialization`。显存有限时先减小 `--num_envs`，并行环境数量也会影响每轮样本量。若只需在仿真中检查已训练模型和观测接口，改用 4 个环境，将 `--from_scratch` 换成 `--checkpoint "$PWD/checkpoints/mixed_stage2/model_9999.pt" --load_model_only --preflight_only`。预检不更新 PPO。

```bash
tensorboard --logdir logs/rsl_rl/g1_navigation_ppo --host 127.0.0.1 --port 6006
```

## 5. 任务和网络

- **地图**　28 × 18 米房间。起点 x 为 −13.325 米，终点 x 为 13.325 米，两端的 y 分别在 [−8.2, 8.2] 米采样。混合布局在桌椅和台阶等原有物体上增加 6 个静态人形、8 个小箱、6 个大箱。地图和起终点采样由 `--spread4_layout` 和入口脚本控制。
- **训练条件**　每回合限时 120 秒。Stage 2 每隔 2 至 6 秒在水平两轴分别施加 ±0.2 m/s 范围内的随机速度增量。成功按无碰撞到达统计，目标半径 0.30 米。训练记录最后一个 2048 局滚动窗口内，2043 局成功，3 局超时，2 局碰撞。这是同一训练场景的在线统计，不能据此推断独立地图或实机成功率。
- **Actor**　13 维基础状态、2 维平面速度、3 维已处理速度指令、2 维相机数据时龄、14 维路径信息、40 维手臂状态，以及头部和腰部各 2560 维深度特征，共 5194 维。路径信息包含 5 个前视点、路径切向、横向误差和路径状态。
- **Critic**　32 维状态、40 维手臂、1 维时间、3136 维高度特征及 5120 维双摄特征，共 8329 维。Actor 和 Critic 分别对手臂状态编码。
- **动作与安全检查**　循环策略输出 `vx, vy, wz`。侧向速度由策略学习。候选指令经双臂扫掠检查后传给冻结行走控制器。启用路径恢复时，持续制动后会尝试安全转向和继续推进。这个仓库提供仿真训练和回放，实机还需对齐传感器、时序、坐标系与控制接口。

## 6. 修改入口

| 目标 | 文件 |
| --- | --- |
| 修改混合房间物体与布局 | [生成脚本](scripts/build_spread4_mixed.py) · [混合地图](scenes/lab_room_compact_spread4e_mixed) |
| 调整采样范围、回合时间和扰动阶段 | [训练入口](scripts/train_simple7_spread4.py) · [回放入口](scripts/play_simple7_spread4.py) |
| 查看路径引导和双臂观测 | [引导配置](isaaclab_nav_task/navigation/config/g1/guided_profile.py) · [全局规划](isaaclab_nav_task/navigation/mdp/navigation/guided_planner.py) |
| 调整奖励和动作筛选 | [奖励配置](isaaclab_nav_task/navigation/config/g1/simple_navigation_profile.py) · [奖励实现](isaaclab_nav_task/navigation/mdp/navigation/simple_navigation_rewards.py) · [双臂预测](isaaclab_nav_task/navigation/mdp/navigation/arm_sweep.py) |
| 修改网络与 PPO | [引导策略](scripts/guided_policy.py) · [学习框架](external/sru-navigation-learning/rsl_rl) |

修改布局时先用 `python scripts/build_spread4_mixed.py --output-dir /tmp/spread4_mixed_check` 生成独立副本。场景源文件与预计算几何、网格必须一起更新，加载器会核对哈希。`scripts/eval_arm_sweep.py` 使用固定的 Stage 1 扰动表，配对评估与 Stage 2 在线指标应分别报告。

本项目基于 [SRU](https://github.com/michaelfyang/sru-pytorch-spatial-learning) 开发。保留[原工程许可](LICENSE)和[学习框架许可](external/sru-navigation-learning/LICENSE)。训练机的路径和服务器标识已从发布配置及底层行走模型的元数据中移除。导航检查点保持原始字节，底层控制器参数和 CPU 推理输出已核对一致。
