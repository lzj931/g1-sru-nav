"""CPU checks of spread4e planning, endpoint sampling and published waypoints."""

import ast
import importlib
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest
import torch


ROOT = Path(__file__).resolve().parents[1]
NAV = ROOT / "isaaclab_nav_task/navigation/mdp/navigation"


def _definitions(path, names):
    """Load pure methods without launching Isaac Sim or the train/play scripts."""
    tree = ast.parse(path.read_text())
    tree.body = [node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef) and node.name in names]
    namespace = {"torch": torch, "np": np}
    exec(compile(tree, str(path), "exec"), namespace)
    return {key: namespace[key] for key in names}


@pytest.fixture(scope="module")
def room():
    terrain_pkg = ModuleType("_guided_terrain")
    terrain_pkg.__path__ = [str(ROOT / "isaaclab_nav_task/terrains")]
    nav_pkg = ModuleType("_guided_nav")
    nav_pkg.__path__ = [str(NAV)]
    methods = _definitions(NAV / "goal_commands.py", {
        "_recompute_path_arclength", "_update_path_tracking", "_interpolate_path_points",
    })
    goals = SimpleNamespace(GeodesicField=object, CellMapSampler=object,
                            RobotNavigationGoalCommand=type("Goal", (), methods))
    with pytest.MonkeyPatch.context() as stub:
        stub.setitem(sys.modules, terrain_pkg.__name__, terrain_pkg)
        stub.setitem(sys.modules, nav_pkg.__name__, nav_pkg)
        stub.setitem(sys.modules, "_guided_nav.goal_commands", goals)
        stub.setitem(sys.modules, "isaaclab.utils.math", SimpleNamespace(
            subtract_frame_transforms=None, transform_points=None))
        terrain = importlib.import_module("_guided_terrain.room_terrain")
        terrain.FULL_SIZE = 40.0
        scene = SimpleNamespace(lab_room_dir=str(ROOT / "scenes/lab_room_compact_spread4e"),
                                avoidance_only=True, low_obstacle_navigation=True)
        terrain.generate_lab_room(0., scene)
        commands = importlib.import_module("_guided_nav.room_commands")
        guided = importlib.import_module("_guided_nav.guided_planner")
        geo = commands.SharedRoomGeodesic([scene._navigation_metadata], "cpu", avoidance_only=True)
        cmd = commands.RoomNavigationGoalCommand()
        cmd.device, cmd._geodesic = "cpu", geo
        cmd.cfg = SimpleNamespace(path_waypoint_count=48, path_waypoint_spacing=1.,
                                  path_seg_search_window=3, path_seg_relock_dist=2.)
        geo.guided_planner = guided.GuidedRoomPlanner(geo.engine, 0.50)
    return cmd, commands


def test_guided_clearance_and_arc_lookahead(room):
    cmd, _ = room
    geo = cmd._geodesic
    endpoints = np.array([[-8.175, -6.175], [-4.075, 4.025], [0.025, 0.025],
                          [4.075, -4.025], [8.175, 6.175]])
    starts = np.column_stack((np.full(len(endpoints), -13.325), endpoints[:, 0]))
    goals = np.column_stack((np.full(len(endpoints), 13.325), endpoints[:, 1]))
    paths = [cmd._plan_waypoint_path(0, geo.snap_route_point(0, a), geo.snap_route_point(0, b))
             for a, b in zip(starts, goals)]
    cmd.path_waypoints_local = torch.stack(paths)
    cmd.num_envs = n = len(paths)
    cmd.path_arclength = torch.zeros(n, 48)
    cmd.path_length = torch.zeros(n)
    cmd._recompute_path_arclength(torch.arange(n))
    assert torch.all((cmd.path_length > 26.) & (cmd.path_length <= 40.))
    assert torch.diff(cmd.path_arclength, dim=1).max() <= 1.00001
    cmd.path_progress = torch.zeros(n)
    cmd.previous_path_progress = torch.zeros(n)
    cmd.path_seg_idx = torch.zeros(n, dtype=torch.long)
    cmd.path_tangent_world = torch.zeros(n, 2)
    cmd.path_cross_track_error = torch.zeros(n)
    points = cmd._interpolate_path_points(torch.arange(0., 40., 0.02).expand(n, -1))
    np.testing.assert_allclose(points[:, 0], starts, atol=1e-5)
    np.testing.assert_allclose(points[:, -1], goals, atol=1e-5)
    # Interpolation follows arc length through corners and clamps at the goal.
    for step in range(0, 2000, 10):
        cmd._update_path_tracking(points[:, step], seed=step == 0)
        expected = torch.minimum(cmd.path_length, torch.full((n,), step * 0.02))
        torch.testing.assert_close(cmd.path_progress, expected, atol=1e-4, rtol=0.)
    for obstacle in geo.metadata[0]["obstacle_polygons"]:
        lo, hi = obstacle["bounds_xy"]
        d = np.maximum(0., np.maximum(lo - points.numpy(), points.numpy() - hi))
        assert np.linalg.norm(d, axis=-1).min() >= 0.50, obstacle["prim"]


def test_brake_replans_only_blocked_reachable_routes_without_changing_goals(room):
    import copy
    cmd = copy.copy(room[0])
    cmd.num_envs = n = 3
    origins = torch.tensor([[0., 400., 0.], [0., -120., 0.], [0., 40., 0.]])
    terrain = SimpleNamespace(terrain_levels=torch.zeros(n, dtype=torch.long), terrain_types=torch.arange(n),
                              terrain_origins=origins[None])
    cmd.env = SimpleNamespace(scene=SimpleNamespace(terrain=terrain))
    positions = torch.tensor([[-2.025, .025, .8], [-2.025, .025, .8], [100., 100., .8]])
    cmd.robot = SimpleNamespace(data=SimpleNamespace(root_pos_w=origins + positions))
    goals = origins + torch.tensor([2.025, .025, .5])
    cmd.goal_position_world = goals.clone()
    cmd.path_waypoints_local = torch.zeros(n, 48, 2)
    cmd.path_arclength = torch.zeros(n, 48)
    for name in ('path_length', 'path_progress', 'previous_path_progress', 'path_cross_track_error'):
        setattr(cmd, name, torch.zeros(n))
    cmd.path_seg_idx = torch.zeros(n, dtype=torch.long)
    cmd.path_tangent_world = torch.zeros(n, 2)
    ok = cmd.replan_blocked(torch.tensor([False, True, True]))
    assert ok.tolist() == [False, True, False]
    torch.testing.assert_close(cmd.goal_position_world, goals)
    assert cmd.path_waypoints_local[[0, 2]].count_nonzero() == 0
    torch.testing.assert_close(cmd.path_waypoints_local[1, 0], positions[1, :2], rtol=0., atol=1e-5)
    torch.testing.assert_close(cmd.path_waypoints_local[1, -1], (goals - origins)[1, :2], rtol=0., atol=1e-5)
    assert cmd.path_length[1] > 4.


def test_hard_margin_and_soft_detour_leave_metric_distance_unchanged(room):
    cmd, commands = room
    grid = np.zeros((100, 100), dtype=np.float32)
    meta = dict(cell_size=.05, full_size=5., border=0., heights=grid,
                walkable=np.ones_like(grid, bool), stairs_mask=np.zeros_like(grid, bool),
                obstacle_polygons=[dict(bounds_xy=np.array([[-.60, .58], [.60, .64]]))])
    geo = commands.SharedRoomGeodesic([meta], "cpu", avoidance_only=True)
    start, goal = (geo.snap_route_point(0, (x, .025)) for x in (-2.025, 2.025))
    direct = geo.engine._field(0, goal)[0][tuple(start)]
    assert direct == pytest.approx(4.05)
    planner = type(cmd._geodesic.guided_planner)(geo.engine, .5)
    geo.guided_planner = planner
    path = planner.plan(start, goal)
    # Straight line is legal at 55.5 cm, but a wider path is cheaper.
    assert path[:, 1].min() < -.10
    with pytest.raises(ValueError, match="clearance"):
        planner.plan(geo.engine.point_cell((.1, .50)), goal)
    assert geo.engine._field(0, goal)[0][tuple(start)] == direct


@pytest.mark.parametrize("script", ["train", "play"])
def test_spread4e_sampler_preserves_radius_and_connected_endpoints(room, script):
    cmd, commands = room
    geo = cmd._geodesic
    module = ROOT / f"scripts/{script}_simple7_spread4.py"
    sample = _definitions(module, {"_random_left_right_sample"})["_random_left_right_sample"]
    sample.__globals__.update(SPAWN_X=-13.325, GOAL_X=13.325, Y_RANGE=(-8.2, 8.2))
    sampler = commands.RoomTrainingSampler.__new__(commands.RoomTrainingSampler)
    # The first pair exceeds the 40 m four-neighbour distance cap. Both
    # entry points must resample it before validating the whole batch.
    samples = iter([-8.175, 8.175, *np.random.default_rng(60).uniform(-8.2, 8.2, 128)])
    sampler.rng = SimpleNamespace(uniform=lambda *args: next(samples))
    sampler.device, sampler.engine, sampler.geodesic = "cpu", geo.engine, geo
    sampler.random_ground_only, sampler.avoidance_only, sampler.active_routes = True, False, {}
    ids, radius = torch.arange(8), torch.full((8,), 40.)
    sampler.begin_batch(ids, radius)
    sample(sampler, ids)
    cells = torch.as_tensor(np.array([route["spawn_ij"] for route in sampler.active_routes.values()]))
    field = geo.compute_field(ids, cells)
    goals, _, _ = sampler.sample_near_geo(ids, field, radius)
    torch.testing.assert_close(goals, torch.full_like(goals, 13.325))
    for route in sampler.active_routes.values():
        assert 2. < route["distance"] <= 40.0001
        assert len(geo.guided_planner.plan(route["spawn_ij"], route["goal_ij"])) <= 48
