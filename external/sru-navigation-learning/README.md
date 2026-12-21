# SRU Navigation Learning

[Paper](https://doi.org/10.1177/02783649251401926) | [Project website](https://michaelfyang.github.io/sru-project-website/)

This repository contains the learning framework for SRU-based visual navigation. It is based on RSL-RL 3.1.2 and keeps the project-specific SRU policy, PPO/SPO/MDPO algorithms, recurrent rollout handling, legacy checkpoints, and deployment exporters.

The Isaac Lab tasks, robot assets, terrain generation, and sensor configuration live in the companion [`sru-navigation-sim`](https://github.com/leggedrobotics/sru-navigation-sim) repository.

## Compatibility

| Component | Supported version |
| --- | --- |
| Isaac Sim | 5.1 |
| Isaac Lab | v2.3.2 |
| Python | 3.11 |
| PyTorch / torchvision | 2.7 / 0.22 |
| TensorDict | 0.7 or newer |
| RSL-RL base | 3.1.2 |
| This distribution | `rsl-rl-lib==3.1.2+sru.1` |

The package uses the native RSL-RL 3.1 TensorDict interface. Environments provide named observation groups, normally mapped as:

```python
obs_groups = {
    "policy": ["policy"],
    "critic": ["critic"],
}
```

Additional environment groups such as `metrics` and `low_level_policy` are not copied into rollout storage unless a configured observation set references them.

## Included functionality

- `ActorCritic`, `ActorCriticRecurrent`, and the visual recurrent `ActorCriticSRU` policy.
- Policy-owned actor and critic observation normalization.
- Scalar/log and optional state-dependent action standard deviation.
- PPO with independent value clipping and actor/critic gradient clipping.
- TensorDict-native SPO.
- MDPO with two policies, two optimizers, mutual distillation, and dual-policy checkpoints.
- Recurrent trajectory batching with temporally consistent SRU dropout masks.
- RND, symmetry, and student-teacher distillation components from the RSL-RL 3.1 framework.
- TensorBoard, Weights & Biases, and Neptune logging.
- JIT and ONNX export for SRU inference; ONNX export uses opset 18 and explicit recurrent state I/O.
- Backward loading of project checkpoints that store `log_std` or external observation normalizers.

## Installation

Use the Python 3.11 environment that runs Isaac Sim 5.1 and Isaac Lab v2.3.2. A typical workspace is:

```text
workspace/
├── sru-navigation-learning/
└── sru-navigation-sim/
```

Install the learning framework first, followed by the simulation extension:

```bash
cd /path/to/workspace/sru-navigation-learning
python -m pip install -e .

cd ../sru-navigation-sim
python -m pip install -e .
```

The distribution name is `rsl-rl-lib`, while its Python import remains `rsl_rl`. An editable install is recommended so Isaac Lab loads this SRU fork instead of an older preinstalled public wheel. It is not necessary to delete files manually from `site-packages`.

Verify the active package after installation:

```bash
python -c "import rsl_rl; print(rsl_rl.__version__); print(rsl_rl.__file__)"
```

The expected version is `3.1.2+sru.1`, and the printed path should point to this checkout when installed editable.

## Use with Isaac Lab

Training is normally launched from the simulation repository, which supplies the environment and serialized runner configuration:

```bash
/path/to/IsaacLab/isaaclab.sh -p /path/to/sru-navigation-sim/scripts/train.py \
  --task Isaac-Nav-PPO-G1-v0 \
  --num_envs 2048 \
  --headless
```

The runner consumes an Isaac Lab `RslRlVecEnvWrapper` and a configuration dictionary with `policy`, `algorithm`, `obs_groups`, and runner fields:

See [`config/dummy_config.yaml`](config/dummy_config.yaml) for the serialized RSL-RL 3.1 layout.

```python
from rsl_rl.runners import OnPolicyRunner

runner = OnPolicyRunner(env, runner_cfg, log_dir=log_dir, device="cuda:0")
runner.learn(num_learning_iterations=max_iterations, init_at_random_ep_len=True)
```

For MDPO, `num_envs` must be even because the two policies collect equally sized halves of the vectorized environment.

## Checkpoints and inference

Native checkpoints save the policy, optimizer, iteration, and policy-owned normalizers. MDPO checkpoints additionally save the second policy and optimizer. The runner also accepts older project checkpoints containing external `obs_norm_state_dict` / `critic_obs_norm_state_dict` fields.

For inference, use the runner helpers so recurrent state is reset correctly when environments finish:

```python
policy = runner.get_inference_policy(device=device)
reset_policy = runner.get_policy_reset(device=device)

actions = policy(observations)
observations, rewards, dones, extras = env.step(actions)
reset_policy(dones)
```

`ActorCriticSRU.export_jit()` and `ActorCriticSRU.export_onnx()` create deployment artifacts with the actor normalizer embedded when normalization is enabled.

## Repository layout

```text
rsl_rl/
├── algorithms/       # PPO, SPO, MDPO, distillation, optimizers
├── env/              # Vectorized-environment protocol
├── modules/          # Actor-critic, SRU, RND, symmetry, student-teacher
├── networks/         # MLP, recurrent memory, normalization, SRU components
├── runners/          # On-policy and distillation runners
├── storage/          # TensorDict rollout storage
└── utils/            # Logging, export, checkpoint, and trajectory helpers
```

## Development checks

Install the development dependencies and run:

```bash
python -m pip install -e '.[dev]'
ruff check rsl_rl setup.py
ruff format --check rsl_rl setup.py
python -m compileall -q rsl_rl
```

The simulation repository contains the end-to-end Isaac Sim environment and training smoke tests.

## Citation

```bibtex
@article{yang2025sru,
  author = {Yang, Fan and Frivik, Per and Hoeller, David and Wang, Chen and Cadena, Cesar and Hutter, Marco},
  title = {Spatially-enhanced recurrent memory for long-range mapless navigation via end-to-end reinforcement learning},
  journal = {The International Journal of Robotics Research},
  year = {2025},
  doi = {10.1177/02783649251401926},
  url = {https://doi.org/10.1177/02783649251401926}
}
```

## License

BSD-3-Clause. See [LICENSE](LICENSE) and [licenses/](licenses/) for dependency notices.
