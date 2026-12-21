#!/usr/bin/env python3
"""Play simple7 in the 28x18 m spread-obstacle room with random long routes."""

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

_original_make = gym.make


def _random_left_right_sample(self, terrain_ids):
    if len(terrain_ids) != len(self._batch_ids):
        raise ValueError("Random left-right sampler requires begin_batch before each reset batch.")

    starts = []
    for index, (env_id, terrain_id) in enumerate(zip(self._batch_ids, terrain_ids.detach().cpu().tolist())):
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
                # A sampled XY can land on a table, stair, or the reserved
                # clearance band.  Treat that as a rejected candidate and
                # retry inside the same left/right ranges.
                spawn_ij = self.geodesic.snap_route_point(terrain_id, spawn_xy)
                goal_ij = self.geodesic.snap_route_point(terrain_id, goal_xy)
            except ValueError:
                continue
            distance = float(self.engine._field(0, goal_ij)[0][tuple(spawn_ij)])
            if self.geodesic.guided_planner is not None:
                # Reject over-radius pairs here, before sample_near_geo validates the batch.
                if not 2.0 < distance <= min(float(self._radius[index]), 40.0) + 1.e-4:
                    continue
            if 0.5 < distance < 1.0e8:
                route = dict(
                    name="play_random_left_to_right",
                    spawn_ij=spawn_ij,
                    goal_ij=goal_ij,
                    spawn_xy=spawn_xy,
                    goal_xy=goal_xy,
                    task="ground",
                    flight_id=None,
                    direction=0,
                    distance=distance,
                    play_only=True,
                )
                break
        if route is None:
            raise ValueError(
                "Could not sample a valid left-to-right route after 128 attempts: "
                f"spawn_x={SPAWN_X}, goal_x={GOAL_X}, y={Y_RANGE}"
            )
        self.active_routes[env_id] = route
        starts.append(spawn_ij)
    return self._coordinates(starts)


def _make_spread_scene(*args, **kwargs):
    cfg = kwargs.get("cfg")
    if cfg is not None:
        from isaaclab_nav_task.navigation.config.g1.avoidance_profile import AvoidanceRoomTerrainCfg
        from isaaclab_nav_task.navigation.mdp.navigation.room_commands import RoomTrainingSampler
        import isaaclab_nav_task.terrains.room_terrain as room_terrain
        from scripts.spread4_layout import saved_layout, scene_dir

        layout = spread_args.spread4_layout or saved_layout(getattr(cfg, 'play_checkpoint_dir', None))
        scene = scene_dir(layout)

        # The baked spread scene uses a 40 m navigation tile for the 28x18 m room.
        room_terrain.FULL_SIZE = FULL_SIZE
        room_terrain.BORDER = 1.0
        room_terrain.CELL_SIZE = 0.05

        generator = cfg.scene.terrain.terrain_generator
        generator.size = (FULL_SIZE, FULL_SIZE)
        generator.num_rows = 1
        generator.num_cols = 1
        generator.sub_terrains = {
            scene.name: AvoidanceRoomTerrainCfg(lab_room_dir=str(scene)),
        }
        cfg.room_avoidance_scene_dir = str(scene)
        cfg.episode_length_s = EPISODE_LENGTH_S

        command = cfg.commands.robot_goal
        command.initial_goal_radius = 40.0
        command.max_goal_radius = 40.0
        command.room_ground_distance_range = (2.0, 40.0)
        command.room_focus_distance_range = (2.0, 40.0)
        command.room_eval_task = "ground"
        RoomTrainingSampler.sample = _random_left_right_sample

        cfg.viewer.origin_type = "world"
        cfg.viewer.eye = (0.0, 0.0, 34.0)
        cfg.viewer.lookat = (0.0, 0.0, 0.0)
        cfg.viewer.resolution = (1600, 1000)

        print(
            f"[PLAY spread4] 28x18 m room, layout={layout}, "
            f"spawn_x={SPAWN_X}, goal_x={GOAL_X}, y={Y_RANGE}, episode_length_s={EPISODE_LENGTH_S}, "
            "random left-to-right routes, world-fixed camera, "
            f"scene={scene}",
            flush=True,
        )

    return _original_make(*args, **kwargs)


parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
parser.add_argument('--spread4_layout', choices=('original', 'mixed'))
spread_args, sys.argv[1:] = parser.parse_known_args()
gym.make = _make_spread_scene
sys.path.insert(0, str(PROJECT / "scripts"))
sys.path.insert(0, str(PROJECT))
runpy.run_path(str(PROJECT / "scripts" / "play.py"), run_name="__main__")
