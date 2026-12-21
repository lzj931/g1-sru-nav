#!/usr/bin/env python3
"""Build a compact furnished avoidance room using the existing USD baker.

Only CPU asset conversion runs here. Source assets and the old scene are copied
unchanged; the new USD layer overrides the floor/walls and adds static furniture.
"""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys


ROOM_SIZE = (14.0, 9.0)
SCENE_ID = "lab_room_compact"
OBJECT_POSITION_FACTOR = 0.6
# Keep the exit from the low-stair/table passage open after packing the room.
OBJECT_LAYOUT_OFFSETS = {'/Room/cube1_01': (.35, 0., 0.)}
FURNITURE = (
    dict(id='table_01', kind='table', xy=(-2.3, -1.1), yaw=0., size=(1.6, .8), height=.78),
    dict(id='table_02', kind='table', xy=(4.5, 1.85), yaw=90., size=(1.4, .8), height=.75),
    dict(id='chair_01', kind='chair', xy=(-4.7, -2.6), yaw=90.),
    dict(id='chair_02', kind='chair', xy=(-0.5, -2.8), yaw=0.),
    dict(id='chair_03', kind='chair', xy=(1.15, 3.2), yaw=-90.),
    dict(id='chair_04', kind='chair', xy=(2.8, 2.4), yaw=90.),
)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def hashes(directory):
    return {str(p.relative_to(directory)): sha(p) for p in sorted(directory.rglob('*')) if p.is_file()}


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def bootstrap_usd():
    if importlib.util.find_spec('pxr') is not None:
        return
    base = Path(sys.prefix) / 'lib/python3.11/site-packages/isaacsim'
    libraries = sorted((base / 'extscache').glob('omni.usd.libs-*'))
    if not libraries or os.environ.get('_SRU_FURNITURE_BOOTSTRAPPED') == '1':
        raise RuntimeError('Use the sru-nav-2573 Python environment')
    library = libraries[-1]
    env = os.environ.copy()
    env.pop('PYTHONHOME', None)
    env.pop('LD_PRELOAD', None)
    env.update(PYTHONPATH=str(library), _SRU_FURNITURE_BOOTSTRAPPED='1',
               LD_LIBRARY_PATH=':'.join(map(str, [Path(sys.prefix) / 'lib', library / 'bin', base / 'kit'])))
    raise SystemExit(subprocess.call([sys.executable, str(Path(__file__).resolve()), *sys.argv[1:]], env=env))


def author_scene(source, original_records):
    from pxr import Gf, Usd, UsdGeom, UsdPhysics
    path = source / 'room_furnished.usda'
    stage = Usd.Stage.CreateNew(str(path))
    stage.GetRootLayer().subLayerPaths = ['room_avoidance.usda']
    UsdGeom.SetStageMetersPerUnit(stage, 1.)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    stage.SetDefaultPrim(stage.GetPrimAtPath('/Room'))
    width, depth = ROOM_SIZE
    overrides = {
        'Floor': ((0., 0., -.1), (width, depth, .2)),
        'Wall_Back': ((0., depth / 2 - .05, 1.5), (width, .1, 3.)),
        'Wall_Front': ((0., -depth / 2 + .05, 1.5), (width, .1, 3.)),
        'Wall_Left': ((-width / 2 + .05, 0., 1.5), (.1, depth - .2, 3.)),
        'Wall_Right': ((width / 2 - .05, 0., 1.5), (.1, depth - .2, 3.)),
    }
    for name, (position, scale) in overrides.items():
        prim = stage.OverridePrim('/Room/' + name)
        prim.GetAttribute('xformOp:translate').Set(Gf.Vec3d(*position))
        prim.GetAttribute('xformOp:scale').Set(Gf.Vec3f(*scale))

    # Move whole source assemblies toward the room centre. Matrix translation
    # preserves all joint-free object dimensions, rotations and relative parts.
    import numpy as np
    object_records = [r for r in original_records
                      if r['prim'] != '/Room/Floor' and not r['prim'].startswith('/Room/Wall_')]
    roots = sorted({'/'.join(r['prim'].split('/')[:3]) for r in object_records})
    translations = {}
    cache = UsdGeom.XformCache(Usd.TimeCode.Default())
    units = float(UsdGeom.GetStageMetersPerUnit(stage))
    for root in roots:
        members = [r for r in object_records if r['prim'].startswith(root + '/')]
        lower = np.min([r['min_m'] for r in members], axis=0)
        upper = np.max([r['max_m'] for r in members], axis=0)
        centre = (lower + upper) / 2
        delta = np.r_[(OBJECT_POSITION_FACTOR - 1.) * centre[:2], 0.]
        delta += np.asarray(OBJECT_LAYOUT_OFFSETS.get(root, (0., 0., 0.)))
        translations[root] = delta.tolist()
        prim = stage.GetPrimAtPath(root)
        xform = UsdGeom.Xformable(prim)
        reset = xform.GetResetXformStack()
        world = Gf.Matrix4d(cache.GetLocalToWorldTransform(prim))
        world.SetTranslateOnly(world.ExtractTranslation() + Gf.Vec3d(*(delta / units)))
        parent = Gf.Matrix4d(1.) if reset else cache.GetParentToWorldTransform(prim)
        xform.MakeMatrixXform().Set(world * parent.GetInverse())
        xform.SetResetXformStack(reset)

    def cube(path, position, size, color):
        shape = UsdGeom.Cube.Define(stage, path)
        shape.CreateSizeAttr(1.)
        shape.AddTranslateOp().Set(Gf.Vec3d(*position))
        shape.AddScaleOp().Set(Gf.Vec3f(*size))
        shape.CreateDisplayColorAttr([Gf.Vec3f(*color)])
        UsdPhysics.CollisionAPI.Apply(shape.GetPrim()).CreateCollisionEnabledAttr(True)

    UsdGeom.Xform.Define(stage, '/Room/Furniture')
    for item in FURNITURE:
        root = '/Room/Furniture/' + item['id']
        obj = UsdGeom.Xform.Define(stage, root)
        obj.AddTranslateOp().Set(Gf.Vec3d(*item['xy'], 0.))
        obj.AddRotateZOp().Set(item['yaw'])
        if item['kind'] == 'table':
            length, depth = item['size']
            height = item['height']
            cube(root + '/Top', (0., 0., height - .025), (length, depth, .05), (.55, .36, .19))
            for index, (x, y) in enumerate(((-1, -1), (-1, 1), (1, -1), (1, 1)), 1):
                cube(root + f'/Leg_{index}', (x * (length / 2 - .075), y * (depth / 2 - .075), (height - .05) / 2),
                     (.065, .065, height - .05), (.20, .22, .24))
        else:
            cube(root + '/Seat', (0., 0., .445), (.50, .50, .05), (.16, .35, .55))
            cube(root + '/Back', (0., .22, .685), (.50, .06, .43), (.16, .35, .55))
            for index, (x, y) in enumerate(((-1, -1), (-1, 1), (1, -1), (1, 1)), 1):
                cube(root + f'/Leg_{index}', (x * .20, y * .20, .21), (.045, .045, .42), (.20, .22, .24))
    stage.GetRootLayer().Save()
    return path, translations


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--original-room-dir', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--baker', type=Path, default=Path(__file__).with_name('bake_usd_room.py'))
    args = parser.parse_args()
    bootstrap_usd()
    import numpy as np
    original = args.original_room_dir.resolve(strict=True)
    output = args.output_dir.resolve()
    if output.exists() or original in output.parents or output == original:
        raise ValueError('Output must be a new, separate scene directory')
    before = hashes(original)
    shutil.copytree(original / 'source', output / 'source')
    prior = json.loads((original / "baked/manifest.json").read_text())
    source, translations = author_scene(output / "source", prior["geometry"])
    navigation = json.loads((original / 'navigation.json').read_text())
    forced = set(navigation['force_bypass_prims'])
    furniture_roots = ['/Room/Furniture/' + item['id'] for item in FURNITURE]
    baker_path = args.baker.resolve(strict=True)
    spec = importlib.util.spec_from_file_location('furnished_room_baker', baker_path)
    baker = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(baker)
    original_geometry = baker.geometry

    def geometry(*parameters):
        vertices, faces, owners, records = original_geometry(*parameters)
        for record in records:
            if record['prim'] in forced or any(record['prim'].startswith(root + '/') for root in furniture_roots):
                record.update(role='obstacle', transition_axis=0, forced_bypass=True)
        return vertices, faces, owners, records

    baker.geometry = geometry
    previous_argv = sys.argv
    try:
        sys.argv = [str(baker_path), '--scene', str(source), '--output-dir', str(output / 'baked')]
        baker.main()
    finally:
        sys.argv = previous_argv
    manifest = json.loads((output / 'baked/manifest.json').read_text())
    records = manifest['geometry']
    furniture = []
    for item, root in zip(FURNITURE, furniture_roots):
        members = [record for record in records if record['prim'].startswith(root + '/')]
        assert len(members) == (5 if item['kind'] == 'table' else 6), root
        prims = [record['prim'] for record in members]
        forced.update(prims)
        navigation['avoidance_obstacle_groups'].append(dict(id=item['id'], kind='furniture', prims=prims))
        furniture.append(dict(item, prims=prims,
            min_m=np.min([record['min_m'] for record in members], axis=0).tolist(),
            max_m=np.max([record['max_m'] for record in members], axis=0).tolist()))

    def bounds(root):
        members = [record for record in records if record['prim'].startswith(root + '/')]
        return (np.min([record['min_m'] for record in members], axis=0),
                np.max([record['max_m'] for record in members], axis=0))

    passages = []
    for identifier, lower_root, upper_root, axis in (
        ('low_stair_table', '/Room/Furniture/table_01', '/Room/stair_platform_ramp', 1),
        ('main_stair_table', '/Room/staircase', '/Room/Furniture/table_02', 1),
        ('table_chair', '/Room/Furniture/chair_04', '/Room/Furniture/table_02', 0),
    ):
        lo_a, hi_a = bounds(lower_root)
        lo_b, hi_b = bounds(upper_root)
        gap = float(lo_b[axis] - hi_a[axis])
        across = 1 - axis
        span = (max(lo_a[across], lo_b[across]), min(hi_a[across], hi_b[across]))
        assert .9 <= gap <= 1.2 and span[1] - span[0] >= .3, (identifier, gap, span)
        line = np.zeros((2, 2))
        line[:, axis] = (hi_a[axis] + lo_b[axis]) / 2
        line[:, across] = [span[0] - .25, span[1] + .25]
        passages.append(dict(id=identifier, between=[lower_root, upper_root],
                             opening_m=gap, centreline_xy=line.tolist()))
    navigation.update(scene_id=SCENE_ID, force_bypass_prims=sorted(forced),
                      room_size_m=list(ROOM_SIZE), furniture=furniture,
                      passages=passages,
                      layout_translations=translations,
                      notes=['14x9m compact floor; obstacle assemblies keep their physical size and move closer together.',
                             'Tables/chairs are static physical obstacles; their complete XY footprint must be bypassed.',
                             'Existing 50/20/30 stair/ground mix remains; ground endpoints and paths use furniture constraints.'])
    write_json(output / 'navigation.json', navigation)
    manifest.update(scene_id=SCENE_ID, task_mode='avoidance_only',
                    force_bypass_prims=sorted(forced), original_scene_geometry_sha256=before['baked/geometry.npz'])
    write_json(output / 'baked/manifest.json', manifest)
    old_records = {record['prim']: record for record in prior['geometry']}
    unchanged = []
    with np.load(original / 'baked/geometry.npz', allow_pickle=False) as old, np.load(output / 'baked/geometry.npz', allow_pickle=False) as new:
        for record in records:
            name = record['prim']
            if name not in old_records or name in {'/Room/' + part for part in ('Floor', 'Wall_Back', 'Wall_Front', 'Wall_Left', 'Wall_Right')}:
                continue
            prior_record = old_records[name]
            def arrays(data, entry):
                v, f = entry['vertex_start'], entry['face_start']
                return (data['vertices'][v:v + entry['vertex_count']],
                        data['faces'][f:f + entry['face_count']] - v)
            for left, right in zip(arrays(old, prior_record), arrays(new, record)):
                if left.shape[1:] == (3,) and left.dtype.kind == 'f':
                    root = '/'.join(name.split('/')[:3])
                    np.testing.assert_allclose(left + np.asarray(translations[root]), right, rtol=0, atol=1e-6, err_msg=name)
                else:
                    assert np.array_equal(left, right), name
            assert record['display_color'] == prior_record['display_color'], name
            unchanged.append(name)
        assert len(unchanged) == 15 and len(records) == 54
    with np.load(output / 'baked/grid.npz', allow_pickle=False) as grid:
        assert not grid['stairs_mask'].any() and not grid['transition_axis'].any()
        for item in furniture:
            x0, y0 = item['min_m'][:2]
            x1, y1 = item['max_m'][:2]
            xs = -11 + (np.arange(440) + .5) * .05
            ys = 11 - (np.arange(440) + .5) * .05
            footprint = (xs[None, :] >= x0 - 1e-6) & (xs[None, :] <= x1 + 1e-6) & (ys[:, None] >= y0 - 1e-6) & (ys[:, None] <= y1 + 1e-6)
            assert footprint.any() and not grid['walkable'][footprint].any(), item['id']
    assert hashes(original) == before, 'Original scene changed'
    copied = hashes(output / 'source')
    assert all(copied[name[7:]] == digest for name, digest in before.items() if name.startswith('source/'))
    write_json(output / 'verification.json', dict(room_size_m=ROOM_SIZE, table_count=2, chair_count=4,
        geometry_count=len(records), furniture_primitives=34, forced_bypass_primitives=len(forced),
        original_scene_unchanged=True, original_nonroom_geometry_translation_only=unchanged, layout_translations=translations, passages=passages,
        all_furniture_footprints_nonwalkable=True, simulator_started=False, training_started=False))
    (output / 'README.txt').write_text('14×9米拥挤实验室避障地图：2张桌子、4把椅子，楼梯和立柱只调整位置，尺寸保持。\n'
        '三处主要通道物理净宽约0.98/0.98/1.05米；几何约束和路径图同步重建。\n'
        '家具含桌面/椅座/靠背/实体支腿，均有静态碰撞，整件占地必须绕行。\n'
        '物理渲染/碰撞共用同一三角网格；导航网格和安全成本同步更新。\n'
        '原lab_room、lab_room_avoidance及lab_room_furnished保持不变；当前simple7使用本地图。\n')
    print(json.dumps(dict(output=str(output), geometry_count=len(records), table_count=2, chair_count=4,
                          room_size_m=ROOM_SIZE, forced_bypass_primitives=len(forced))))


if __name__ == '__main__':
    main()
