"""Verify the bundled DD gait export before launching Isaac."""
import json
import hashlib
from pathlib import Path

PENDING_CONFIG = "isaaclab_nav_task/navigation/config/g1/flat_locomotion_pending.json"
POLICY_FILE = "isaaclab_nav_task/navigation/assets/data/Policies/locomotion/g1/policy_dd_gait.pt"
EXPECTED_SHA256 = "10f62b2fe397569be7ccdada0e3dd5760328bbdf608cf97cb6062c6a9ad8c979"
SOURCE_SHA256 = "f4bd72a482b9fd4cf639586f2c8b6b66075dfd4e85c489c108dfb0c904ad5473"
ADAPTER_FILE = "isaaclab_nav_task/navigation/mdp/navigation/actions/dd_gait_observations.py"


class FlatLocomotionNotReady(RuntimeError):
    pass


def flat_locomotion_preparation_status(project_root=None):
    root = Path(project_root) if project_root is not None else Path(__file__).resolve().parents[1]
    path = root / PENDING_CONFIG
    missing = []
    policy = root / POLICY_FILE
    manifest_file = policy.with_suffix(".json")
    if not policy.is_file():
        missing.append("冻结的平地运控模型尚未提供")
    elif hashlib.sha256(policy.read_bytes()).hexdigest() != EXPECTED_SHA256:
        missing.append("平地运控模型SHA256与已核验的打包版本不符")
    if not manifest_file.is_file():
        missing.append("缺少DD gait接口清单")
    else:
        manifest = json.loads(manifest_file.read_text())
        contract = manifest.get("contract", {})
        if (manifest.get("export_sha256") != EXPECTED_SHA256
                or manifest.get("source", {}).get("checkpoint_sha256") != SOURCE_SHA256
                or contract.get("input_shape") != ["batch", 980]
                or contract.get("output_shape") != ["batch", 29]
                or contract.get("requires_vision") is not False):
            missing.append("DD gait接口或来源清单不匹配")
    adapter = (root / ADAPTER_FILE).is_file()
    if not adapter:
        missing.append("缺少DD gait历史观测适配器")
    ready = not missing
    return dict(ready=ready, status="verified_model_and_adapter" if ready else "not_ready", config=str(path),
        navigation_initialization="random", frozen_locomotion=True,
        model_file=str(policy) if policy.is_file() else None, model_sha256=EXPECTED_SHA256,
        source_commit=None,
        missing=missing, adapter_implemented=adapter,
        simulation_started=False, training_started=False)


def require_flat_locomotion_ready(project_root=None):
    status = flat_locomotion_preparation_status(project_root)
    if not status["ready"]:
        raise FlatLocomotionNotReady(
            "平地运控尚未就绪：" + "；".join(status["missing"])
            + "。准备配置：" + status["config"]
            + "。已在启动仿真前停止，不会回退到旧腰部运控。")
    return status


if __name__ == "__main__":
    print(json.dumps(flat_locomotion_preparation_status(), ensure_ascii=False, indent=2))
