"""Episode diagnostics only: no reward, success condition, or policy input changes.

Contact forces identify robot links, not the partner in the merged room mesh.
Obstacle attribution uses the matching geometry witness; an absent witness stays
unattributed. Geometry envelope/reserved-space violations are not physical contacts.
"""
from __future__ import annotations

from collections import Counter, deque
import json
import math
from pathlib import Path
import time

import torch

REASONS = ("none", "leg_contact", "upper_contact", "body_envelope", "foot_envelope",
           "bypass_clearance", "out_of_bounds", "fall", "timeout", "other", "base_contact")
EXTRA_OBSTACLES = ("pedestrian", "small_box", "large_box")
OBSTACLES = ("table", "chair", "staircase", "step_platform_ramp", "wall", "other", "unattributed",
             *EXTRA_OBSTACLES)
OUTCOMES = ("success", "unsafe_arrival", "timeout", "fall", "out_of_bounds", "other", "collision")
ARM_SEGMENTS = ("shoulder", "elbow", "wrist")
ARM_TRACE = ("vx_mps", "vy_mps", "wz_radps", "sim_arm_clearance_m")
ARM_PRE_STEPS = 4


def obstacle_identity(prim, groups=()):
    """Return an authored assembly ID and a broad category, never a contact claim."""
    if not prim:
        return "unattributed", "unattributed"
    identifier = next((g["id"] for g in groups if prim in g.get("prims", ())), None)
    # Multiple meshes can belong to a single person or carton, including in
    # inspection tools that have the USD path but no navigation group table.
    if prim.startswith("/Room/Extras/"):
        assembly = prim.split("/", 4)[3]
        for kind in EXTRA_OBSTACLES:
            if assembly.lower().startswith(kind + "_"):
                return identifier or assembly, kind
    text = (identifier or prim).lower()
    if "table" in text:
        kind = "table"
    elif "chair" in text:
        kind = "chair"
    elif "stair_platform_ramp" in text or "step" in text or "ramp" in text:
        kind = "step_platform_ramp"
    elif "staircase" in text or "stair" in text:
        kind = "staircase"
    elif "wall" in text:
        kind = "wall"
    else:
        kind = "other"
    return identifier or prim, kind


def _observe_arm(env, state, history, reset):
    """Latch first upper threshold crossing and four preceding NAV samples on-device."""
    sensor = env.scene.sensors["contact_forces"]
    forces = sensor.data.net_forces_w_history
    if "arm" not in history:
        ids = [i for i, name in enumerate(sensor.body_names) if any(s in name for s in ARM_SEGMENTS)]
        if not ids:
            raise ValueError("Arm diagnostics require shoulder, elbow or wrist sensor links.")
        history["arm"] = dict(
            names=[sensor.body_names[i] for i in ids], ids=torch.tensor(ids, device=forces.device),
            steps=torch.zeros_like(reset, dtype=torch.long),
            trace=forces.new_full((len(reset), ARM_PRE_STEPS + 1, len(ARM_TRACE)), math.nan),
            first=forces.new_zeros((len(reset), 7 + len(ids))),
        )
    arm = history["arm"]
    # RSL-RL starts with a randomized episode_length_buf; count observed steps instead.
    arm["steps"] = torch.where(reset, 0, arm["steps"]) + 1
    arm["first"].masked_fill_(reset[:, None], 0.)
    arm["trace"].masked_fill_(reset[:, None, None], math.nan)
    unlatched = arm["first"][:, 0] == 0
    data = env.scene["robot"].data
    diag = state["diagnostics"]
    sample = torch.stack((data.root_lin_vel_b[:, 0], data.root_lin_vel_b[:, 1], data.root_ang_vel_b[:, 2],
                          diag["arm_clearance_all_m"]), dim=-1)
    updated = torch.cat((sample[:, None], arm["trace"][:, :-1]), dim=1)
    arm["trace"] = torch.where(unlatched[:, None, None], updated, arm["trace"])

    # Isaac Lab stores newest at index 0. Keep *all* links crossing in the oldest
    # positive frame, regardless of which link later experiences the largest force.
    force = forces.index_select(2, arm["ids"]).norm(dim=-1)
    over = force > 1.0  # same strict threshold as simple_navigation_rewards._upper_contact
    age = torch.arange(force.size(1), device=forces.device)
    oldest = torch.where(over.any(dim=2), age, -1).amax(dim=1)
    frame = force.gather(1, oldest.clamp_min(0)[:, None, None].expand(-1, 1, force.size(2))).squeeze(1)
    witness = torch.where(diag["arm_clearance_m"] <= .12, diag.get("arm_obstacle_index", -1), -1)
    detail = torch.stack((arm["steps"], oldest, force.amax(dim=(1, 2)), witness, diag["arm_clearance_m"],
                          diag["leg_collision"], state.get("base_contact", torch.zeros_like(reset))), dim=1)
    arm["first"] = torch.where((unlatched & state["upper_contact"])[:, None],
                               torch.cat((detail, frame > 1.0), dim=1), arm["first"])


def _completed_arm(env, arm, ids, polygons, groups):
    """Copy only completed rows; trace[0] is post-physics, never the pre-contact velocity."""
    records = torch.cat((arm["steps"][:, None], arm["first"], arm["trace"].flatten(1)), dim=1)[ids]
    for record in records.cpu().tolist():
        steps, hit_step, age, peak, witness, swept, leg, base = record[:8]
        duration = steps * env.step_dt
        if not hit_step:
            yield duration, None
            continue
        links = [name for name, hit in zip(arm["names"], record[8:]) if hit]
        sides = {name.split("_", 1)[0] for name in links} & {"left", "right"}
        segments = {s for name in links for s in ARM_SEGMENTS if s in name}
        values = record[8 + len(arm["names"]):]
        samples = []
        for i in range(min(int(hit_step), ARM_PRE_STEPS + 1)):
            start = i * len(ARM_TRACE)
            samples.append({key: value if math.isfinite(value) else None
                            for key, value in zip(ARM_TRACE, values[start:start + len(ARM_TRACE)])})
        prim = polygons[int(witness)]["prim"] if 0 <= witness < len(polygons) else None
        obj, category = obstacle_identity(prim, groups)
        yield duration, dict(
            first_step=int(hit_step),
            first_links=links, first_side="both" if len(sides) > 1 else next(iter(sides), "unknown"),
            first_segment="multiple" if len(segments) > 1 else next(iter(segments), "unknown"),
            first_history_age_steps=int(age) if age >= 0 else None,
            leg_signal_same_nav_step=bool(leg), base_signal_same_nav_step=bool(base),
            contact_step_end_s=hit_step * env.step_dt, step_peak_force_n=peak if math.isfinite(peak) else None,
            sim_low_swept_clearance_m=swept if math.isfinite(swept) else None,
            sim_low_geometry_object=obj, sim_low_geometry_category=category,
            contact_step_end=samples[0], pre_contact=samples[1:],
        )


class ArmStatistics:
    """Supplemental window; simultaneous arm and leg events both count as arm contact."""

    def __init__(self, window_size, step_dt):
        self.window = deque(maxlen=window_size)
        self.step_dt = step_dt
        self.totals = Counter(episodes=0, upper_contact=0, collision=0, upper_and_collision=0, timeout=0, success=0)
        self.episode_indices = Counter()

    def add(self, outcome, duration, event):
        self.window.append((outcome, duration, event))
        self.totals["episodes"] += 1
        self.totals[outcome] += 1
        if event is not None:
            self.totals["upper_contact"] += 1
            self.totals["upper_and_collision"] += int(outcome == "collision")

    def write_episodes(self, log_dir, step, records):
        """Optional evaluation-only stream, separate from the rolling train summary."""
        if not log_dir:
            raise ValueError("arm_episode_jsonl requires a dedicated evaluation log_dir.")
        path = Path(log_dir) / "arm_episodes.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        # Refuse to mix pairs from independent evaluations in one file.
        with path.open("a" if self.episode_indices else "x", encoding="utf-8") as stream:
            for env_id, outcome, duration, event in records:
                row = dict(env_id=env_id, episode_index=self.episode_indices[env_id], common_step=step,
                           outcome=outcome, duration_s=duration, upper_contact=event is not None, arm_event=event)
                stream.write(json.dumps(row, allow_nan=False) + "\n")
                self.episode_indices[env_id] += 1

    def metrics(self):
        events = [e for _, _, e in self.window if e is not None]
        result = {"Diagnostics/arm_upper_contact_rate_all": len(events) / max(1, len(self.window)),
                  "Diagnostics/arm_contact_episodes": float(len(events))}
        arrivals = [t for outcome, t, _ in self.window if outcome == "success"]
        if arrivals:
            result["Navigation/arrival_time_s"] = sum(arrivals) / len(arrivals)
        if not events:
            return result
        for key, labels in (("first_side", ("left", "right", "both")),
                            ("first_segment", (*ARM_SEGMENTS, "multiple"))):
            counts = Counter(e[key] for e in events)
            for label in labels:
                result[f"Diagnostics/arm_first_{label}_share"] = counts[label] / len(events)
        pre = [e["pre_contact"][0] for e in events if e["pre_contact"]]
        result["Diagnostics/arm_pre_contact_samples"] = float(len(pre))
        for key in ARM_TRACE:
            values = [p[key] for p in pre if p[key] is not None]
            if values:
                # Opposite turn directions or lateral motions must not cancel out.
                if key in ("vy_mps", "wz_radps"):
                    values = [abs(v) for v in values]
                    key = "abs_" + key
                result[f"Diagnostics/arm_pre_{key}"] = sum(values) / len(values)
        return result

    def report(self):
        events = [dict(outcome=outcome, **event) for outcome, _, event in self.window if event is not None]
        return dict(
            definition="Window: all completed episodes, including simultaneous leg/arm contacts. First shares: "
                       "among upper-contact episodes, tied links kept. First means oldest shoulder/elbow/wrist "
                       "net force >1 N sample, history age 0 = newest physics step. Contact partner unknown: "
                       "self vs environment is unresolved. sim_low_geometry is nearest low-obstacle arm sweep "
                       "within 0.12 m, not a measured partner. sim_arm_clearance_m is the simulated two-arm "
                       "minimum at the NAV sample. pre_contact is newest-first measured base-frame motion at "
                       "previous NAV boundaries, not impact velocity. Missing values excluded. Arrival time: "
                       "successful episodes only, counting observed steps. Cumulative: current process only.",
            nav_step_s=self.step_dt, window_episodes=len(self.window), window_upper_contacts=len(events),
            window_first_links=dict(Counter(link for e in events for link in e["first_links"])),
            window_first_sides=dict(Counter(e["first_side"] for e in events)),
            window_first_segments=dict(Counter(e["first_segment"] for e in events)),
            window_contact_events=events, cumulative=dict(self.totals),
        )


class EpisodeStatistics:
    """Each completed episode enters once; every chart has an explicit denominator."""

    def __init__(self, window_size=2048, *, collision_only=False, arm_step_dt=None):
        self.collision_only = collision_only
        self.arm = ArmStatistics(window_size, arm_step_dt) if arm_step_dt is not None else None
        self.window = deque(maxlen=window_size)
        self.outcomes = Counter()
        self.reasons = Counter()
        self.obstacles = Counter()
        self.objects = Counter()
        self.contacts = Counter()
        self.last_export = 0.0

    def add(self, outcome, reason="none", obstacle="unattributed", object_id="unattributed", contacts=()):
        row = (outcome, reason, obstacle, object_id, tuple(sorted(set(contacts))))
        self.window.append(row)
        self.outcomes[outcome] += 1
        if outcome != "success":
            self.reasons[reason] += 1
            self.obstacles[obstacle] += 1
            self.objects[object_id] += 1
            self.contacts.update(row[4])

    def metrics(self):
        outcomes = Counter(row[0] for row in self.window)
        failed = [row for row in self.window if row[0] != "success"]
        reasons = Counter(row[1] for row in failed)
        obstacles = Counter(row[2] for row in failed)
        contacts = Counter(kind for row in failed for kind in row[4])
        outcome_names = tuple(name for name in OUTCOMES if name != "unsafe_arrival") if self.collision_only else OUTCOMES
        reason_names = ("leg_contact", "upper_contact", "base_contact", "fall", "timeout", "out_of_bounds", "other") if self.collision_only else REASONS[1:]
        result = {f"Outcome/{name}": outcomes[name] / max(len(self.window), 1) for name in outcome_names}
        result.update({f"Failure/reason/{name}": reasons[name] / max(len(failed), 1) for name in reason_names})
        result.update({f"Failure/obstacle/{name}": obstacles[name] / max(len(failed), 1) for name in OBSTACLES})
        result.update({f"Failure/contact/{name}": contacts[name] / max(len(failed), 1) for name in OBSTACLES})
        result.update({"Diagnostics/window_episodes": float(len(self.window)),
                       "Diagnostics/failed_episodes": float(len(failed))})
        if self.arm is not None:
            result.update(self.arm.metrics())
        return result

    def export(self, log_dir, *, force=False):
        if not log_dir or (not force and time.monotonic() - self.last_export < 30.0):
            return
        failed = [row for row in self.window if row[0] != "success"]
        report = dict(
            schema_version=3 if self.collision_only else 2,
            success_criteria="collision_free_arrival" if self.collision_only else "legacy_geometry_compliant_arrival",
            definition="Outcome: share of completed episodes. Failure: first safety violation, share of failed episodes. "
                       "Without a recorded safety violation use terminal failure. Obstacle identity is geometry attribution, "
                       "not a contact-pair measurement. Failure/contact records any force contact during a failed episode; "
                       "contact categories may overlap. Simultaneous terminal priority: collision > fall > boundary > timeout > unsafe > success.",
            window_episodes=len(self.window), window_failures=len(failed),
            metrics=self.metrics(),
            window_objects=dict(Counter(row[3] for row in failed).most_common()),
            cumulative=dict(episodes=sum(self.outcomes.values()), outcomes=dict(self.outcomes),
                            first_failure_reasons=dict(self.reasons), obstacles=dict(self.obstacles),
                            objects=dict(self.objects.most_common()), contact_obstacles=dict(self.contacts)),
        )
        if self.arm is not None:
            report["arm_diagnostics"] = self.arm.report()
        path = Path(log_dir) / "failure_stats.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        temporary.replace(path)
        self.last_export = time.monotonic()


@torch.no_grad()
def observe_step(env, state):
    """Latch the first invalidating safety event before automatic episode reset."""
    lengths = env.episode_length_buf
    history = getattr(env, "_navigation_failure_history", None)
    if history is not None and history["step"] == env.common_step_counter:
        return
    if history is None:
        metadata = env.scene.terrain.rough_preview_metadata[0]
        groups = metadata.get("low_obstacle_groups", ())
        category_lookup = [OBSTACLES.index("unattributed")] + [
            OBSTACLES.index(obstacle_identity(p["prim"], groups)[1]) for p in metadata["low_obstacle_polygons"]]
        history = dict(reason=torch.zeros_like(lengths), object_index=torch.full_like(lengths, -1),
                       contacts=torch.zeros((len(lengths), len(OBSTACLES)), device=lengths.device, dtype=torch.bool),
                       category_lookup=torch.tensor(category_lookup, device=lengths.device, dtype=torch.long))
        reset = torch.ones_like(lengths, dtype=torch.bool)
    else:
        reset = (lengths <= 1) | (lengths <= history["lengths"])
    reason = torch.zeros_like(lengths)
    index = torch.full_like(lengths, -1)
    diagnostics = state["diagnostics"]
    if getattr(env.cfg, "arm_sweep_diagnostics", False):
        _observe_arm(env, state, history, reset)
    collision_only = getattr(env.cfg, "navigation_success_criteria", {}).get("mode") == "collision_free_arrival"
    # Under the new contract, geometric margins are diagnostics, never failure
    # reasons. A later actual contact still receives its own object attribution.
    if not collision_only:
        for mask, name, witness in (
            (diagnostics["geometry_violation"], "bypass_clearance", "bypass_obstacle_index"),
            (diagnostics["foot_low_clearance_m"] <= 0., "foot_envelope", "foot_obstacle_index"),
            (diagnostics["body_low_clearance_m"] <= 0., "body_envelope", "body_obstacle_index"),
        ):
            reason = torch.where(mask, REASONS.index(name), reason)
            index = torch.where(mask, diagnostics.get(witness, torch.full_like(index, -1)), index)
    mask = state["boundary"]["outside_bounds" if collision_only else "nonfloor_violation"]
    reason = torch.where(mask, REASONS.index("out_of_bounds"), reason)
    index = torch.where(mask, -1, index)
    mask = state.get("base_contact", torch.zeros_like(reason, dtype=torch.bool))
    reason = torch.where(mask, REASONS.index("base_contact"), reason)
    base_witness = torch.where(diagnostics["body_low_clearance_m"] <= .12,
                              diagnostics.get("body_obstacle_index", torch.full_like(index, -1)), -1)
    index = torch.where(mask, base_witness, index)
    base_mask = mask
    mask = state["upper_contact"]
    reason = torch.where(mask, REASONS.index("upper_contact"), reason)
    # A floor strike during a fall must not be assigned to distant furniture.
    witness = torch.where(diagnostics["body_low_clearance_m"] <= .12,
                          diagnostics.get("body_obstacle_index", torch.full_like(index, -1)), -1)
    index = torch.where(mask, witness, index)
    upper_index = witness
    mask = diagnostics["leg_collision"]
    reason = torch.where(mask, REASONS.index("leg_contact"), reason)
    index = torch.where(mask, diagnostics.get("leg_obstacle_index", torch.full_like(index, -1)), index)
    history["contacts"][reset] = False
    for contact, witness in ((base_mask, base_witness), (state["upper_contact"], upper_index),
                             (diagnostics["leg_collision"], diagnostics.get("leg_obstacle_index", torch.full_like(index, -1)))):
        category = history["category_lookup"][(witness + 1).clamp(0, len(history["category_lookup"]) - 1)]
        # OR, rather than assigning False, preserves earlier contacts in a category.
        history["contacts"] |= torch.nn.functional.one_hot(category, len(OBSTACLES)).bool() & contact[:, None]
    empty = reset | (history["reason"] == 0)
    history["reason"] = torch.where(empty, reason, history["reason"])
    history["object_index"] = torch.where(empty, index, history["object_index"])
    history.update(step=env.common_step_counter, lengths=lengths.clone())
    env._navigation_failure_history = history


@torch.no_grad()
def collect_completed(env, env_ids):
    """Called BEFORE ManagerBasedRLEnv resets commands, sensors and lengths."""
    statistics = getattr(env, "_navigation_episode_statistics", None)
    if statistics is None:
        collision_only = getattr(env.cfg, "navigation_success_criteria", {}).get("mode") == "collision_free_arrival"
        statistics = EpisodeStatistics(getattr(env.cfg, "navigation_metrics_window", 2048), collision_only=collision_only,
                                       arm_step_dt=env.step_dt if getattr(env.cfg, "arm_sweep_diagnostics", False) else None)
        env._navigation_episode_statistics = statistics
    ids = torch.arange(env.num_envs, device=env.device)[env_ids] if isinstance(env_ids, slice) else torch.as_tensor(
        env_ids, device=env.device, dtype=torch.long)
    cached = getattr(env, "_simple7_step", None)
    history = getattr(env, "_navigation_failure_history", None)
    if not ids.numel() or cached is None or cached[0] != env.common_step_counter or history is None:
        return statistics.metrics()  # startup/manual reset is not a completed episode
    ids = ids[(env.episode_length_buf[ids] > 0) & env.termination_manager.dones[ids]]
    if statistics.arm is not None:
        # A manual reset after an automatic one can still see the old done mask.
        if "collected" not in history:
            history["collected"] = torch.full_like(env.episode_length_buf, -1)
        previous = history["collected"][ids]
        ids = ids[previous < 0 if getattr(env.cfg, "arm_first_episode_only", False)
                  else previous != env.common_step_counter]
        history["collected"][ids] = env.common_step_counter
    terms = {name: env.termination_manager.get_term(name)[ids].detach().cpu().tolist()
             for name in env.termination_manager.active_terms}
    reasons = history["reason"][ids].detach().cpu().tolist()
    indices = history["object_index"][ids].detach().cpu().tolist()
    contacts = history["contacts"][ids].detach().cpu().tolist()
    metadata = env.scene.terrain.rough_preview_metadata[0]
    polygons, groups = metadata["low_obstacle_polygons"], metadata.get("low_obstacle_groups", ())
    write_episodes = statistics.arm is not None and getattr(env.cfg, "arm_episode_jsonl", False)
    if statistics.arm is not None:
        arm_records = _completed_arm(env, history["arm"], ids, polygons, groups)
        if write_episodes:
            completed_ids = ids.cpu().tolist()
            rows = []
    for offset, (reason_code, object_index) in enumerate(zip(reasons, indices)):
        active = {key for key, values in terms.items() if values[offset]}
        if "avoidance_collision" in active:
            outcome = "collision"
        elif active.intersection(("base_contact", "drop_termination", "large_pitch_angle", "terrain_fall")):
            outcome = "fall"
        elif "avoidance_nonfloor" in active:
            outcome = "out_of_bounds"
        elif "time_out" in active:
            outcome = "timeout"
        elif "avoidance_unsafe_goal" in active:
            outcome = "unsafe_arrival"
        elif active == {"early_termination"}:
            outcome = "success"
        else:
            outcome = "other"
        if statistics.arm is not None:
            duration, event = next(arm_records)
            statistics.arm.add(outcome, duration, event)
            if write_episodes:
                rows.append((completed_ids[offset], outcome, duration, event))
        if outcome == "success":
            statistics.add(outcome)
            continue
        reason = REASONS[reason_code] if reason_code else (
            outcome if outcome in ("fall", "timeout", "out_of_bounds") else "other")
        prim = polygons[object_index]["prim"] if 0 <= object_index < len(polygons) else None
        object_id, obstacle = obstacle_identity(prim, groups)
        statistics.add(outcome, reason, obstacle, object_id,
                       contacts=[kind for kind, observed in zip(OBSTACLES, contacts[offset]) if observed])
    if write_episodes and rows:
        statistics.arm.write_episodes(getattr(env.cfg, "log_dir", None), env.common_step_counter, rows)
    statistics.export(getattr(env.cfg, "log_dir", None))
    return statistics.metrics()


def concise_environment_metrics(log):
    names = {"Metrics/robot_goal/path_cross_track": "Navigation/path_cross_track_m",
             "Metrics/robot_goal/cruise_velocity": "Navigation/cruise_speed_mps",
             "Metrics/robot_goal/geo_distance": "Navigation/route_distance_m"}
    return {target: log[source] for source, target in names.items() if source in log}
