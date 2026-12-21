#!/usr/bin/env python3
"""Build the static pedestrian + carton variant of the 28 x 18 m spread4e room."""
from pathlib import Path
import argparse
import json
import shutil

from bake_usd_room import bake_scene, bootstrap_usd, sha

SCENES = Path(__file__).resolve().parents[1] / 'scenes'
BASE = SCENES / 'lab_room_compact_spread4e'
SCENE_ID = BASE.name + '_mixed'
# (X, Y, yaw in degrees), world metres. The left and right endpoint strips stay clear.
PLACEMENTS = {
    'pedestrian': [(-10.4, 3.9, -30), (-7.6, -.6, 63), (-3.1, -4.0, 150),
                   (1.52, 3.0, -45), (5.4, -1.8, 90), (10.9, 1.3, 165)],
    'small_box': [(-11.0, -6.4, 20), (-8.0, 2.3, 0), (-5.2, 4.6, 35), (-2.5, 1.5, 0),
                  (1.1, -6.8, -15), (4.1, 6.9, 0), (7.3, -5.8, 25), (11.6, -4.4, 0)],
    'large_box': [(-10.2, -2.46, 0), (-5.0, -5.8, 15), (-3.9, 6.85, 90),
                  (3.0, -1.2, -20), (7.05, 1.65, 0), (11.5, 4.4, 90)],
}
CARTONS = {'small_box': ((.42, .34, .30), (.91, .60, .24)),
           'large_box': ((.86, .66, 1.10), (.66, .34, .14))}


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')


def author_carton(path, size, color):
    from pxr import Gf, Usd, UsdGeom, UsdPhysics
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageMetersPerUnit(stage, 1.)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, '/Box').GetPrim())
    # Two panels and a flush band of packing tape form one solid cuboid. No
    # sticking-out detail, gaps, or thin floating surfaces in the depth image.
    w, d, h = size
    band = .14 * w
    panel = (w - band) / 2
    for name, x, width, rgb in [('Left', -(w + band) / 4, panel, color),
                                ('Tape', 0., band, (.98, .82, .51)),
                                ('Right', (w + band) / 4, panel, color)]:
        part = UsdGeom.Cube.Define(stage, '/Box/' + name)
        part.CreateSizeAttr(1.)
        part.AddTranslateOp().Set(Gf.Vec3d(x, 0., h / 2))
        part.AddScaleOp().Set(Gf.Vec3f(width, d, h))
        part.CreateDisplayColorAttr([Gf.Vec3f(*rgb)])
        UsdPhysics.CollisionAPI.Apply(part.GetPrim()).CreateCollisionEnabledAttr(True)
    stage.GetRootLayer().Save()


def compose(source):
    from pxr import Gf, Usd, UsdGeom
    from spread4_people import author_people
    author_people(source)
    for kind, args in CARTONS.items():
        author_carton(source / f'{kind}.usda', *args)
    path = source / 'room_mixed.usda'
    stage = Usd.Stage.CreateNew(str(path))
    stage.GetRootLayer().subLayerPaths = ['room_furnished.usda']
    UsdGeom.SetStageMetersPerUnit(stage, 1.)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    stage.SetDefaultPrim(stage.GetPrimAtPath('/Room'))
    items = []
    for kind, locations in PLACEMENTS.items():
        for i, (x, y, yaw) in enumerate(locations, 1):
            name = f'{kind}_{i:02d}'
            asset = kind if kind != 'pedestrian' else ('pedestrian_standing' if i % 2 else 'pedestrian_stride')
            obj = UsdGeom.Xform.Define(stage, '/Room/Extras/' + name)
            obj.GetPrim().GetReferences().AddReference(f'./{asset}.usda')
            obj.AddTranslateOp().Set(Gf.Vec3d(x, y, 0.))
            obj.AddRotateZOp().Set(float(yaw))
            prims = [str(p.GetPath()) for p in Usd.PrimRange(obj.GetPrim()) if p.IsA(UsdGeom.Gprim)]
            if not prims:
                raise ValueError(f'Empty reference for {name}')
            items.append(dict(id=name, kind=kind, asset=f'{asset}.usda', xy=[x, y], yaw=yaw, prims=prims))
    stage.GetRootLayer().Save()
    return path, items


def build(output):
    import numpy as np
    if output.exists() or BASE in output.parents:
        raise ValueError('Choose a new directory outside the original room.')
    nav = json.loads((BASE / 'navigation.json').read_text())
    source = output / 'source'
    shutil.copytree(BASE / 'source', source)
    scene, extras = compose(source)
    for item in extras:
        # The runtime groups static props using the furniture bypass rules.
        nav['avoidance_obstacle_groups'].append(dict(id=item['id'], kind='furniture', prims=item['prims']))
        nav['force_bypass_prims'].extend(item['prims'])
    nav.update(scene_id=SCENE_ID, extras=extras)
    nav['notes'].append('Static figures and cartons use the same triangles for depth and collision.')
    baked = output / 'baked'
    bake_scene(scene, baked, full_size=40., force_bypass_prims=nav['force_bypass_prims'])
    manifest = json.loads((baked / 'manifest.json').read_text())
    manifest.update(scene_id=SCENE_ID, task_mode='avoidance_only', force_bypass_prims=nav['force_bypass_prims'],
                    original_scene_geometry_sha256=sha(BASE / 'baked/geometry.npz'))
    records = {r['prim']: r for r in manifest['geometry']}
    bounds = {name: np.array([r['min_m'], r['max_m']])[:, :2] for name, r in records.items()
              if r['role'] == 'obstacle' and not name.startswith('/Room/Extras/')}
    with np.load(baked / 'grid.npz') as grid:
        surface, walkable = grid['top_prim_index'], grid['walkable']
        if grid['stairs_mask'].any() or walkable.shape != (760, 760):
            raise ValueError('Invalid spread4e avoidance grid')
    for item in extras:
        parts = [records[name] for name in item['prims']]
        if not all(r['original_collision_enabled'] and r['watertight'] and r['forced_bypass'] for r in parts):
            raise ValueError(f'Invalid static geometry for {item["id"]}')
        visible = np.isin(surface, [i for i, name in enumerate(records) if name in item['prims']])
        if not visible.any() or walkable[visible].any():
            raise ValueError(f'Missing or traversable obstacle {item["id"]}')
        lo = np.min([r['min_m'] for r in parts], axis=0)
        hi = np.max([r['max_m'] for r in parts], axis=0)
        if abs(lo[2]) > 1e-5:
            raise ValueError(f'Floating or sunken asset {item["id"]}')
        bounds[item['id']] = np.array([lo[:2], hi[:2]])
        item.update(min_m=lo.tolist(), max_m=hi.tolist())
    for item in extras:
        lo, hi = bounds[item['id']]
        gap, nearest = min((float(np.linalg.norm(np.maximum(0., np.maximum(a - hi, lo - b)))), name)
                           for name, (a, b) in bounds.items() if name != item['id'])
        if gap < 1.10:
            raise ValueError(f'{item["id"]} too close to {nearest} ({gap:.3f} m)')
        item['min_gap_m'] = gap
    write_json(output / 'navigation.json', nav)
    write_json(baked / 'manifest.json', manifest)
    report = dict(scene_id=SCENE_ID, added_objects={k: len(v) for k, v in PLACEMENTS.items()},
                  min_added_gap_m=min(item['min_gap_m'] for item in extras),
                  geometry_count=len(records), forced_bypass_primitives=len(nav['force_bypass_prims']))
    write_json(output / 'verification.json', report)
    print(json.dumps(report))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=SCENES / SCENE_ID)
    args = parser.parse_args()
    bootstrap_usd(__file__)
    build(args.output_dir.resolve())
