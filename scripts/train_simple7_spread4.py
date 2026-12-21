#!/usr/bin/env python3
"""Train simple7 on the expanded spread4e room.

The regular ``train.py`` entry point intentionally keeps the compact room as
its reproducible default.  This wrapper selects the play-only spread4e USD,
uses the same left-to-right task distribution as the corresponding play
script, and then delegates all PPO/checkpoint handling to ``train.py``.
"""

from __future__ import annotations

import argparse
import runpy
import sys
from pathlib import Path

import gymnasium as gym


PROJECT = Path(__file__).resolve().parents[1]
FULL_SIZE = 40.0
# Grid-centred lines just inside the left and right walls.
SPAWN_X = -13.325
GOAL_X = 13.325
Y_RANGE = (-8.2, 8.2)
EPISODE_LENGTH_S = 120.0


def _random_left_right_sample(self, terrain_ids):
    """Sample valid long routes with spawn on the left and goal on the right."""
    if len(terrain_ids) != len(self._batch_ids):
        raise ValueError("Random left-right sampler requires begin_batch before each reset batch.")

    starts = []
    for env_id, terrain_id, radius in zip(self._batch_ids, terrain_ids.detach().cpu().tolist(), self._radius):
        terrain_id = int(terrain_id)
        route = None
        for _ in range(128):
            spawn_xy = (
                SPAWN_X,
                float(self.rng.uniform(*Y_RANGE)),
            )
            goal_xy = (
                GOAL_X,
                float(self.rng.uniform(*Y_RANGE)),
            )
            try:
                spawn_ij = self.geodesic.snap_route_point(terrain_id, spawn_xy)
                goal_ij = self.geodesic.snap_route_point(terrain_id, goal_xy)
            except ValueError:
                continue
            distance = float(self.engine._field(0, goal_ij)[0][tuple(spawn_ij)])
            if not (2.0 < distance <= min(float(radius), 40.0) + 1.0e-4):
                continue
            if self.random_ground_only:
                cells = self.engine.trace_path(0, spawn_ij, goal_ij)
                if (self.engine._height_cpu[0][cells[:, 0], cells[:, 1]] >= 0.10).any():
                    continue
            route = dict(
                name="spread4_left_to_right",
                spawn_ij=spawn_ij,
                goal_ij=goal_ij,
                spawn_xy=spawn_xy,
                goal_xy=goal_xy,
                task="ground",
                flight_id=None,
                direction=0,
                distance=distance,
                play_only=False,
            )
            break
        if route is None:
            raise ValueError(
                "Could not sample a valid spread4e left-to-right route after 128 attempts: "
                f"spawn_x={SPAWN_X}, goal_x={GOAL_X}, y={Y_RANGE}, radius={float(radius):.2f}"
            )
        if self.avoidance_only:
            self._record_sample(route)
        self.active_routes[env_id] = route
        starts.append(spawn_ij)
    return self._coordinates(starts)


_original_make = gym.make


def _make_spread_scene(*args, spread4_stage=None, spread4_layout='original', **kwargs):
    cfg = kwargs.get("cfg")
    if cfg is not None:
        from isaaclab_nav_task.navigation.config.g1.avoidance_profile import AvoidanceRoomTerrainCfg
        from isaaclab_nav_task.navigation.mdp.navigation.room_commands import RoomTrainingSampler
        import isaaclab_nav_task.terrains.room_terrain as room_terrain
        from scripts.spread4_layout import scene_dir

        scene = scene_dir(spread4_layout)
        room_terrain.FULL_SIZE = FULL_SIZE
        room_terrain.BORDER = 1.0
        room_terrain.CELL_SIZE = 0.05

        generator = cfg.scene.terrain.terrain_generator
        generator.size = (FULL_SIZE, FULL_SIZE)
        generator.num_rows = 1
        # Each environment gets a distinct world origin.  A 40m tile is much
        # larger than the compact map, so the command below should normally be
        # launched with a reduced --num_envs value such as 512.
        generator.num_cols = cfg.scene.num_envs
        generator.sub_terrains = {
            scene.name: AvoidanceRoomTerrainCfg(lab_room_dir=str(scene)),
        }
        cfg.room_avoidance_scene_dir = str(scene)
        cfg.episode_length_s = EPISODE_LENGTH_S
        # Resolve after train.py has restored the arm guard from the checkpoint.
        # An explicit stage (including 0) always wins for controlled comparisons.
        if spread4_stage is None:
            spread4_stage = 2 if getattr(cfg, "arm_guard_enabled", False) else 0
        if spread4_stage:
            from isaaclab_nav_task.navigation.config.g1.simple_navigation_profile import apply_spread4e_safety_profile
            apply_spread4e_safety_profile(cfg, spread4_stage)

        command = cfg.commands.robot_goal
        command.initial_goal_radius = 40.0
        command.max_goal_radius = 40.0
        command.room_ground_distance_range = (2.0, 40.0)
        command.room_focus_distance_range = (2.0, 40.0)
        command.room_eval_task = "ground"
        RoomTrainingSampler.sample = _random_left_right_sample

        print(
            "[TRAIN spread4e] 28x18m expanded obstacle room, "
            f"spawn_x={SPAWN_X}, goal_x={GOAL_X}, y={Y_RANGE}, episode_length_s={EPISODE_LENGTH_S}, "
            f"layout={spread4_layout}, scene={scene}, num_cols={generator.num_cols}",
            flush=True,
        )
    return _original_make(*args, **kwargs)


if __name__ == "__main__":
    from functools import partial

    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument('--spread4_layout', choices=('original', 'mixed'), default='original',
                        help='Mixed adds static pedestrians, small cartons and large cartons.')
    parser.add_argument("--spread4_stage", type=int, choices=(0, 1, 2),
                        help="0: original spread4e, 1: arm TTC and wider braking, 2: also reduce pushes. "
                             "Defaults to 2 with arm guard enabled, otherwise 0.")
    spread_args, sys.argv[1:] = parser.parse_known_args()
    gym.make = partial(_make_spread_scene, **vars(spread_args))
    sys.path.insert(0, str(PROJECT / "scripts"))
    sys.path.insert(0, str(PROJECT))
    runpy.run_path(str(PROJECT / "scripts" / "train.py"), run_name="__main__")
