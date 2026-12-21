"""Floor boundaries and performance-based curriculum for room_avoidance.

No simulator imports: CPU tests can exercise the real grid indexing and reset
semantics. Geometry diagnostics use the v2 reward snapshot taken before reset.
This module never changes frozen locomotion weights or observation dimensions.
"""
from __future__ import annotations

from collections import deque
import copy

import numpy as np
import torch


_STAGES = (
    dict(low=0.30, max_distance=4.0, hard=0.0),
    dict(low=0.60, max_distance=6.0, hard=0.20),
    dict(low=0.60, max_distance=8.0, hard=0.20),
)
_FOCUS_SETTINGS = dict(low=0.70, max_distance=6.0, hard=0.0)


def _focus_distance_range(command):
    configured = getattr(command.cfg, "room_focus_distance_range", None)
    if configured is None:
        return [2., 6.]
    try:
        values = tuple(configured)
        if len(values) != 2 or any(isinstance(value, (bool, np.bool_)) for value in values):
            raise ValueError
        distances = [float(value) for value in values]
        if not np.isfinite(distances).all() or not .5 <= distances[0] <= distances[1]:
            raise ValueError
    except (TypeError, ValueError, OverflowError):
        raise ValueError("Focus distance range requires finite 0.5 <= minimum <= maximum metres.") from None
    return distances


def _focus_signature(command):
    """Sampling contract, deliberately independent of the soft reward distance."""
    weights = getattr(command.cfg, "room_low_obstacle_group_weights", None)
    if not isinstance(weights, dict) or set(weights) != {"stair_platform_ramp", "main_staircase"}:
        raise ValueError("Low-step focus requires both physical obstacle group weights (5:2).")
    weights = {key: float(value) for key, value in sorted(weights.items())}
    if (not np.isfinite(list(weights.values())).all() or min(weights.values()) <= 0.
            or not np.isclose(weights["stair_platform_ramp"] / weights["main_staircase"], 2.5)):
        raise ValueError("Low-step focus requires positive stair_platform_ramp:main_staircase weights 5:2.")
    return dict(version=1, stage=1, low_probability=.70, ground_distance_range=_focus_distance_range(command),
                hard_pool_probability=0., low_obstacle_group_weights=weights)


def _command(env):
    return env.command_manager.get_term("robot_goal")


def _ids(env, env_ids):
    values = torch.arange(env.num_envs, device=env.device)
    return values[env_ids] if isinstance(env_ids, slice) else torch.as_tensor(
        env_ids, dtype=torch.long, device=env.device)


def _stage_settings(command, stage):
    stage = int(stage)
    if not 0 <= stage < len(_STAGES):
        raise ValueError(f"Unknown avoidance curriculum stage: {stage}")
    cfg = command.cfg
    focus = bool(getattr(cfg, "room_avoidance_focus", False))
    signature = None
    if focus:
        signature = _focus_signature(command)
        stage, settings = 1, dict(_FOCUS_SETTINGS, max_distance=signature["ground_distance_range"][1])
    else:
        settings = _STAGES[stage]
    cfg.room_curriculum_stage = stage
    cfg.room_low_obstacle_probability = settings["low"]
    cfg.room_ground_distance_range = (tuple(signature["ground_distance_range"]) if focus
                                      else (2.0, settings["max_distance"]))
    cfg.room_hard_pool_probability = settings["hard"]
    command.goal_radius.fill_(settings["max_distance"])
    sampler = getattr(command, "_position_sampler", None)
    if sampler is not None:
        if focus:
            sampler.set_low_obstacle_group_weights(cfg.room_low_obstacle_group_weights)
        sampler.set_avoidance_stage(
            stage, settings["low"], ground_distance_range=cfg.room_ground_distance_range,
            hard_pool_probability=settings["hard"],
        )


def _state(env, window_size=128):
    state = getattr(env, "_room_avoidance_curriculum", None)
    if state is None:
        state = dict(version=1, stage=int(getattr(_command(env).cfg, "room_curriculum_stage", 0)),
                     window=deque(maxlen=window_size), completed=0, safe_completed=0,
                     last_step=-1, last_ids=set(), last_safe_rate=0.0, last_low_safe_rate=0.0)
        if getattr(_command(env).cfg, "room_avoidance_focus", False):
            state.update(version=2, stage=1, focus_signature=_focus_signature(_command(env)))
            _stage_settings(_command(env), 1)
        env._room_avoidance_curriculum = state
    if state["window"].maxlen != window_size:
        if state["window"]:
            raise ValueError("Cannot change an active avoidance curriculum's window size.")
        state["window"] = deque(maxlen=window_size)
    return state


def _boundary_geometry(env):
    metadata = env.scene.terrain.rough_preview_metadata
    cached = getattr(env, "_room_avoidance_boundary_geometry", None)
    device = env.scene["robot"].data.root_pos_w.device
    if cached is not None and cached["metadata_id"] == id(metadata) and cached["mask"].device == device:
        return cached
    rows = []
    for tile in metadata:
        walkable = np.asarray(tile["walkable"], dtype=bool)
        heights = np.asarray(tile["heights"])
        stairs = np.asarray(tile["stairs_mask"], dtype=bool)
        # Only actual measured traversable stair/platform surfaces are banned.
        # In particular, a 20cm obstacle is not a walkable stair/platform; the
        # planning clearance mask and its 30cm approach buffer are not used.
        rows.append(stairs | (walkable & (heights >= 0.10)))
    first = metadata[0]
    if any(row.shape != rows[0].shape for row in rows):
        raise ValueError("Avoidance tiles require identical grid dimensions.")
    cached = dict(metadata_id=id(metadata), mask=torch.as_tensor(np.stack(rows), device=device),
                  cell_size=float(first["cell_size"]), border=float(first["border"]),
                  full_size=float(first["full_size"]))
    env._room_avoidance_boundary_geometry = cached
    return cached


@torch.no_grad()
def _boundary_snapshot(env):
    geometry = _boundary_geometry(env)
    key = (env.common_step_counter, geometry["metadata_id"])
    cached = getattr(env, "_room_avoidance_boundary_step", None)
    if cached is not None and cached[0] == key:
        return cached[1]
    terrain = env.scene.terrain
    root = env.scene["robot"].data.root_pos_w
    origins = terrain.terrain_origins[terrain.terrain_levels, terrain.terrain_types]
    xy = root[:, :2] - origins[:, :2]
    finite = torch.isfinite(root).all(-1)
    xy = torch.nan_to_num(xy)
    half_interior = geometry["full_size"] / 2 - geometry["border"]
    column = torch.floor((xy[:, 0] + half_interior) / geometry["cell_size"]).long()
    row = torch.floor((half_interior - xy[:, 1]) / geometry["cell_size"]).long()
    _, height, width = geometry["mask"].shape
    outside = (row < 0) | (row >= height) | (column < 0) | (column >= width)
    tile_ids = terrain.terrain_levels * terrain.terrain_origins.shape[1] + terrain.terrain_types
    violation = (~finite | outside | geometry["mask"][
        tile_ids, row.clamp(0, height - 1), column.clamp(0, width - 1)])
    previous = getattr(env, "_room_avoidance_boundary_history", None)
    lengths = env.episode_length_buf
    if previous is None or previous["metadata_id"] != geometry["metadata_id"]:
        episode = violation.clone()
    else:
        reset = (lengths <= 1) | (lengths <= previous["lengths"])
        episode = (previous["episode"] & ~reset) | violation
    result = dict(nonfloor_violation=violation, episode_nonfloor_violation=episode.clone(),
                  outside_bounds=~finite | outside)
    env._room_avoidance_boundary_history = dict(
        metadata_id=geometry["metadata_id"], lengths=lengths.clone(), episode=episode.clone())
    env._room_avoidance_boundary_step = (key, result)
    return result


def room_avoidance_outside_floor(env):
    """Terminate only after the root enters a true stair/platform grid cell."""
    return _boundary_snapshot(env)["nonfloor_violation"]


def room_navigation_outside_bounds(env):
    """Invalid or outside navigation tile; stair/obstacle proximity is not a failure."""
    return _boundary_snapshot(env)["outside_bounds"]


@torch.no_grad()
def _goal_snapshot(env):
    """Continuous actual-pose dwell, split into compliant success and failure."""
    from .room_low_obstacle_rewards_v2 import _snapshot

    command = _command(env)
    diagnostics = _snapshot(env)
    boundary = _boundary_snapshot(env)
    safe = ~(diagnostics["episode_geometry_violation"] | diagnostics["episode_leg_contact"]
             | boundary["episode_nonfloor_violation"])
    # Called at the original early-termination slot, after the standard
    # timeout/base-contact/drop/angle failures have been computed this step.
    # These failures win if they coincide with a successful dwell interval.
    prior_failures = getattr(env.termination_manager, "terminated", None)
    if prior_failures is not None:
        safe &= ~prior_failures
    position = command.robot.data.root_pos_w
    expected_z = (command.goal_position_world[:, 2] - 0.5
                  + command.robot.data.default_root_state[:, 2] + 0.05)
    at_goal = ((position[:, :2] - command.goal_position_world[:, :2]).norm(dim=1)
               < command.cfg.at_goal_threshold)
    at_goal &= (position[:, 2] - expected_z).abs() < command.cfg.room_goal_height_tolerance
    lengths = env.episode_length_buf
    step = env.common_step_counter
    history = getattr(env, "_room_avoidance_goal_dwell", None)
    if history is not None and history["step"] == step:
        return history
    if history is None:
        count = torch.zeros_like(lengths)
    else:
        reset = (lengths <= 1) | (lengths <= history["lengths"])
        count = torch.where(reset, 0, history["count"])
    count = torch.where(at_goal, count + 1, 0)
    dwell_seconds = getattr(getattr(env, "cfg", None), "room_avoidance_goal_dwell_s", None)
    if dwell_seconds is None:
        required_steps = command.required_time_at_goal_in_steps
    else:
        dwell_seconds = float(dwell_seconds)
        if not np.isfinite(dwell_seconds) or dwell_seconds < 0.0:
            raise ValueError("Avoidance goal dwell must be finite and nonnegative.")
        required_steps = dwell_seconds / env.step_dt
    reached = count > required_steps
    env._room_avoidance_goal_dwell = dict(step=step, lengths=lengths.clone(),
                                         count=count, reached=reached, safe=safe)
    return env._room_avoidance_goal_dwell


def room_avoidance_goal_reached(env):
    """Whole-episode compliant arrival; dwell follows the selected profile."""
    snapshot = _goal_snapshot(env)
    result = snapshot["reached"] & snapshot["safe"]
    _record_goal_result(env, snapshot, result, success=True)
    return result


def room_avoidance_unsafe_goal(env):
    """End an unsafe arrival as failure without waiting for the full timeout."""
    snapshot = _goal_snapshot(env)
    result = snapshot["reached"] & ~snapshot["safe"]
    _record_goal_result(env, snapshot, result, success=False)
    return result


def _record_goal_result(env, snapshot, mask, *, success):
    key = "recorded_safe_goal" if success else "recorded_unsafe_goal"
    tracker = getattr(_command(env), "goal_reached_buffer", None)
    if tracker is not None and not snapshot.get(key, False):
        ids = mask.nonzero(as_tuple=True)[0]
        if ids.numel():
            tracker.add(mask.float() if success else torch.zeros_like(mask, dtype=torch.float), ids)
        snapshot[key] = True


def room_avoidance_time_out(env):
    """Every timeout is a failure, regardless of an earlier sticky goal visit."""
    result = env.episode_length_buf >= env.max_episode_length
    tracker = getattr(_command(env), "goal_reached_buffer", None)
    ids = result.nonzero(as_tuple=True)[0]
    if tracker is not None and ids.numel():
        tracker.add(torch.zeros_like(result, dtype=torch.float), ids)
    return result


def room_avoidance_safe_goal(env, command_name, sigmoid, T_r, probability, flat, ratio):
    """Keep v2 goal shaping but also deny reward after entering a staircase."""
    if getattr(getattr(env, "cfg", None), "room_avoidance_goal_dwell_s", None) == 0.0:
        # The avoidance-only task ends on its first safe arrival. Command.compute
        # updates time_at_goal AFTER reward.compute, so the old sparse/sticky
        # reward mask could otherwise pay no goal reward on that terminal step.
        # Pay four seconds of the existing proximity potential once instead.
        # RewardManager multiplies by step_dt, preserving its approximate scale
        # across navigation rates (weight 1.5 / T_r .1 -> at most 60 per episode).
        command = _command(env)
        goal = _goal_snapshot(env)
        delta = command.goal_position_world - command.robot.data.root_pos_w
        distance = delta[:, :2].norm(dim=1) if flat else delta.norm(dim=1)
        potential = 1.0 / (1.0 + torch.square(distance / sigmoid))
        efficiency = torch.ones_like(potential)
        if ratio:
            efficiency = command.initial_distance_to_goal / torch.maximum(
                command.distance_traveled, command.initial_distance_to_goal).clamp_min(1e-6)
        bonus = potential * efficiency * (4.0 / (T_r * env.step_dt))
        return torch.where(goal["reached"] & goal["safe"], bonus, torch.zeros_like(bonus))
    from .room_low_obstacle_rewards_v2 import room_low_obstacle_v2_safe_goal

    result = room_low_obstacle_v2_safe_goal(env, command_name, sigmoid, T_r, probability, flat, ratio)
    return torch.where(_boundary_snapshot(env)["episode_nonfloor_violation"], 0.0, result)


def _metrics(state):
    window = list(state["window"])
    low = [row["safe"] for row in window if row["low"]]
    safe_rate = sum(row["safe"] for row in window) / max(len(window), 1)
    low_rate = sum(low) / max(len(low), 1)
    focus = state.get("focus_signature")
    settings = (dict(_FOCUS_SETTINGS, max_distance=focus["ground_distance_range"][1])
                if focus is not None else _STAGES[state["stage"]])
    metrics = dict(stage=float(state["stage"]), safe_success_rate=float(safe_rate),
                low_safe_success_rate=float(low_rate), window_episodes=float(len(window)),
                low_window_episodes=float(len(low)), completed_episodes=float(state["completed"]),
                low_probability=settings["low"], ground_max_distance=settings["max_distance"],
                hard_pool_probability=settings["hard"],
                last_promoted_safe_rate=state["last_safe_rate"],
                last_promoted_low_safe_rate=state["last_low_safe_rate"])
    if focus is not None:
        ground = [row["safe"] for row in window if not row["low"]]
        metrics.update(focus_fixed_stage=1., ground_probability=1. - settings["low"],
                       realized_low_task_fraction=len(low) / max(len(window), 1),
                       ground_window_episodes=float(len(ground)),
                       ground_safe_success_rate=sum(ground) / max(len(ground), 1),
                       ground_realized_task_fraction=len(ground) / max(len(window), 1))
        weights = focus["low_obstacle_group_weights"]
        for group, weight in weights.items():
            group_rows = [row for row in window if row.get("obstacle_id") == group]
            metrics[f"{group}_task_probability"] = settings["low"] * weight / sum(weights.values())
            metrics[f"{group}_window_episodes"] = float(len(group_rows))
            metrics[f"{group}_safe_success_rate"] = sum(row["safe"] for row in group_rows) / max(len(group_rows), 1)
            metrics[f"{group}_realized_task_fraction"] = len(group_rows) / max(len(window), 1)
    return metrics


@torch.no_grad()
def room_avoidance_curriculum(env, env_ids, *, window_size=128, min_low_episodes=32,
                             promote_success_rate=0.80, promote_low_success_rate=0.70):
    """Advance after compliant terminal successes over a full recent window.

    Startup reset has no pre-reset geometry snapshot and is ignored. Old-stage
    episodes still running after promotion do not enter the new-stage window.
    """
    from .room_low_obstacle_rewards_v2 import room_low_obstacle_v2_cached_diagnostics

    command = _command(env)
    state = _state(env, window_size)
    if getattr(command.cfg, "room_avoidance_evaluation", False):
        return _metrics(state)
    if state.pop("skip_next_curriculum_reset", False):
        return _metrics(state)
    ids = _ids(env, env_ids)
    diagnostics = room_low_obstacle_v2_cached_diagnostics(env)
    if diagnostics is None or ids.numel() == 0:
        return _metrics(state)
    if state["last_step"] != env.common_step_counter:
        state["last_step"], state["last_ids"] = env.common_step_counter, set()
    boundary = _boundary_snapshot(env)
    reached = env.termination_manager.get_term("early_termination")
    criteria = getattr(getattr(env, "cfg", None), "navigation_success_criteria", {})
    if criteria.get("mode") == "collision_free_arrival":
        # early_termination already applies the current collision-only contract.
        safe = reached.clone()
    else:
        safe = reached & ~(diagnostics["episode_geometry_violation"] | diagnostics["episode_leg_contact"]
                           | boundary["episode_nonfloor_violation"])
    # All configured failures, including simultaneous timeout/base contact,
    # win over a goal mask. `early_termination` is the sole successful ending.
    for name in env.termination_manager.active_terms:
        if name != "early_termination":
            safe &= ~env.termination_manager.get_term(name)
    sampler = getattr(command, "_position_sampler", None)
    routes = {} if sampler is None else sampler.active_routes
    safe_cpu = safe.detach().cpu().tolist()
    lengths_cpu = env.episode_length_buf.detach().cpu().tolist()
    for env_id in ids.detach().cpu().tolist():
        if env_id in state["last_ids"] or lengths_cpu[env_id] == 0:
            continue
        state["last_ids"].add(env_id)
        route = routes.get(env_id)
        if route is None or int(route.get("curriculum_stage", -1)) != state["stage"]:
            continue
        result = bool(safe_cpu[env_id])
        row = dict(safe=result, low=route["task"] == "low_obstacle")
        if "focus_signature" in state:
            row["obstacle_id"] = route.get("obstacle_id")
        state["window"].append(row)
        state["completed"] += 1
        state["safe_completed"] += int(result)
    metrics = _metrics(state)
    if ("focus_signature" not in state and state["stage"] < len(_STAGES) - 1 and len(state["window"]) == window_size
            and metrics["safe_success_rate"] >= promote_success_rate
            and metrics["low_window_episodes"] >= min_low_episodes
            and metrics["low_safe_success_rate"] >= promote_low_success_rate):
        state["last_safe_rate"] = metrics["safe_success_rate"]
        state["last_low_safe_rate"] = metrics["low_safe_success_rate"]
        state["stage"] += 1
        state["window"].clear()
        _stage_settings(command, state["stage"])
        print(f"[AVOIDANCE] Mastered compliant episodes; promoted to stage {state['stage']} "
              f"(safe={state['last_safe_rate']:.3f}, low_safe={state['last_low_safe_rate']:.3f}).")
    return _metrics(state)


def export_avoidance_state(env):
    """Save curriculum and sampler progress, never robot/physics/LSTM state."""
    command = _command(env)
    if not getattr(command.cfg, "room_avoidance_only", False):
        return None
    state = _state(env)
    result = {key: copy.deepcopy(value) for key, value in state.items()
              if key not in ("last_step", "last_ids", "window", "skip_next_curriculum_reset")}
    result["window"] = list(state["window"])
    result["window_size"] = state["window"].maxlen
    criteria = getattr(getattr(env, "cfg", None), "navigation_success_criteria", {})
    if criteria.get("mode") == "collision_free_arrival":
        result["success_criteria"] = dict(criteria)
    sampler = getattr(command, "_position_sampler", None)
    result["sampler"] = sampler.export_state() if sampler is not None else None
    return result


def restore_avoidance_state(env, saved):
    """Restore a training curriculum before new episode resets are sampled."""
    command = _command(env)
    if not getattr(command.cfg, "room_avoidance_only", False) or saved is None:
        return False
    if getattr(command.cfg, "room_avoidance_evaluation", False):
        return False
    current_criteria = getattr(getattr(env, "cfg", None), "navigation_success_criteria", None)
    if saved.get("success_criteria") != current_criteria:
        raise ValueError("Success criteria changed; use model-only loading so old success windows are not mixed into the new run.")
    focus = bool(getattr(command.cfg, "room_avoidance_focus", False))
    saved_focus = saved.get("focus_signature")
    if saved.get("version") not in (1, 2) or not 0 <= int(saved.get("stage", -1)) < len(_STAGES):
        raise ValueError("Incompatible room avoidance curriculum checkpoint.")
    if saved.get("version") == 2 and saved_focus is None:
        raise ValueError("Focus curriculum checkpoint is missing its sampling contract.")
    if saved_focus is not None:
        if (saved.get("version") != 2 or not focus
                or saved_focus != _focus_signature(command) or saved["stage"] != 1):
            raise ValueError("Incompatible low-step focus curriculum/checkpoint configuration.")
        sampler_state = saved.get("sampler")
        if sampler_state is not None:
            summary = sampler_state["summary"]
            if (sampler_state.get("version") != 2
                    or sampler_state.get("low_obstacle_group_weights") != saved_focus["low_obstacle_group_weights"]
                    or summary["stage"] != 1 or summary["low_obstacle_probability"] != .70
                    or list(summary["ground_distance_range"]) != saved_focus["ground_distance_range"]
                    or summary["hard_pool_probability"] != 0.):
                raise ValueError("Focus curriculum and sampler checkpoint sampling contracts differ.")
    window_size = int(saved.get("window_size", 128))
    if window_size < 1 or len(saved["window"]) > window_size:
        raise ValueError("Invalid avoidance curriculum window.")
    if saved_focus is not None and any(
            row["low"] and row.get("obstacle_id") not in saved_focus["low_obstacle_group_weights"]
            for row in saved["window"]):
        raise ValueError("Focus curriculum window is missing a known physical obstacle group.")
    if focus and saved_focus is None:
        # Explicit legacy -> focus migration: preserve the RNG stream, but do
        # not mix old 60% episodes/metrics into the new 70%, 5:2 regime.
        state = _state(env, window_size)
        state.update(version=2, stage=1, focus_signature=_focus_signature(command),
                     completed=0, safe_completed=0, last_safe_rate=0., last_low_safe_rate=0.,
                     last_step=-1, last_ids=set(), skip_next_curriculum_reset=True)
        state["window"] = deque(maxlen=window_size)
        command._initialize_position_sampling()
        _stage_settings(command, 1)
        if saved.get("sampler") is not None:
            command._position_sampler.import_state(saved["sampler"],
                preserve_sampling_configuration=True, reset_sample_counts=True)
        print("[AVOIDANCE] Migrated legacy curriculum to fixed low-step focus stage 1; old task windows cleared.")
        return True
    state = _state(env, window_size)
    for key in ("stage", "completed", "safe_completed", "last_safe_rate", "last_low_safe_rate"):
        state[key] = copy.deepcopy(saved[key])
    state["window"] = deque(copy.deepcopy(saved["window"]), maxlen=window_size)
    state["last_step"], state["last_ids"] = -1, set()
    state["skip_next_curriculum_reset"] = True
    command._initialize_position_sampling()
    if saved.get("sampler") is not None:
        command._position_sampler.import_state(saved["sampler"])
    _stage_settings(command, state["stage"])
    return True
