#!/usr/bin/env python3
"""Bake composed USD geometry and a matching navigation grid, without a simulator.

Grid cells are sampled at their centers; rows run +Y to -Y, columns -X to +X.
No scale correction, obstacle dilation, or source USD modification is performed.
"""
from pathlib import Path
import argparse
import hashlib
import importlib.util
import json
import os
import subprocess
import sys


def bootstrap_usd(entry=__file__):
    if importlib.util.find_spec('pxr') is not None:
        return
    base = Path(sys.prefix) / 'lib/python3.11/site-packages/isaacsim'
    libraries = sorted((base / 'extscache').glob('omni.usd.libs-*'))
    if not libraries or os.environ.get('_SRU_USD_BAKE_BOOTSTRAPPED') == '1':
        raise RuntimeError('Use the sru-nav-2573 Python environment (USD libraries required).')
    library = libraries[-1]
    env = os.environ.copy()
    env.pop('PYTHONHOME', None)
    env.pop('LD_PRELOAD', None)
    env.update(PYTHONPATH=str(library), _SRU_USD_BAKE_BOOTSTRAPPED='1',
               LD_LIBRARY_PATH=':'.join(map(str, [Path(sys.prefix) / 'lib', library / 'bin', base / 'kit'])))
    raise SystemExit(subprocess.call([sys.executable, str(Path(entry).resolve()), *sys.argv[1:]], env=env))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def triangulate(points, indices, np):
    """Preserve planar polygon boundaries; convex fan or concave ear clipping."""
    polygon = points[indices]
    normal = np.cross(polygon - polygon[0], np.roll(polygon, -1, axis=0) - polygon[0]).sum(axis=0)
    norm = np.linalg.norm(normal)
    if norm < 1e-12:
        raise ValueError('Degenerate polygon')
    normal /= norm
    if np.max(np.abs((polygon - polygon[0]) @ normal)) > max(1., np.ptp(polygon, axis=0).max()) * 2e-6:
        raise ValueError('Nonplanar polygon: explicit source triangulation is required')
    p = np.delete(polygon, np.argmax(np.abs(normal)), axis=1)
    cross = lambda a, b: a[0]*b[1] - a[1]*b[0]
    signed_area = sum(cross(p[i], p[(i+1) % len(p)]) for i in range(len(p)))
    sign = 1 if signed_area > 0 else -1
    convex = all(sign * cross(p[(i+1) % len(p)]-p[i], p[(i+2) % len(p)]-p[(i+1) % len(p)]) > -1e-10
                 for i in range(len(p)))
    if convex:
        return [[indices[0], indices[i], indices[i+1]] for i in range(1, len(indices)-1)], True
    remaining, triangles = list(range(len(p))), []
    while len(remaining) > 3:
        for k, b in enumerate(remaining):
            a, c = remaining[k-1], remaining[(k+1) % len(remaining)]
            if sign * cross(p[b]-p[a], p[c]-p[b]) <= 1e-12:
                continue
            others = [q for q in remaining if q not in (a, b, c)]
            if any(all(sign * cross(p[j]-p[i], p[q]-p[i]) >= -1e-12
                       for i, j in ((a,b), (b,c), (c,a))) for q in others):
                continue
            triangles.append([indices[a], indices[b], indices[c]])
            remaining.pop(k)
            break
        else:
            raise ValueError('Non-simple or degenerate polygon cannot be triangulated')
    triangles.append([indices[q] for q in remaining])
    return triangles, False


def geometry(stage, np, Usd, UsdGeom, UsdPhysics):
    import trimesh
    from pxr import Gf
    units, up = float(UsdGeom.GetStageMetersPerUnit(stage)), str(UsdGeom.GetStageUpAxis(stage))
    if up not in ('Y', 'Z'):
        raise ValueError('Unsupported USD up axis: ' + up)
    vertices, faces, owners, records = [], [], [], []
    xforms = UsdGeom.XformCache(Usd.TimeCode.Default())
    offset = 0
    for prim in stage.Traverse():
        if prim.IsInstance():
            raise ValueError('Instance proxies must be expanded before baking: ' + str(prim.GetPath()))
        if prim.HasAuthoredPayloads() and not prim.IsLoaded():
            raise ValueError('Payload is not loaded: ' + str(prim.GetPath()))
        if not prim.IsA(UsdGeom.Gprim) or UsdGeom.Imageable(prim).ComputeVisibility() == 'invisible':
            continue
        path, gprim = str(prim.GetPath()), UsdGeom.Gprim(prim)
        if UsdGeom.Imageable(prim).ComputePurpose() == 'guide':
            raise ValueError('Visible guide geometry requires an explicit inclusion decision: ' + path)
        convex_count = concave_count = 0
        if prim.IsA(UsdGeom.Cube):
            half = float(UsdGeom.Cube(prim).GetSizeAttr().Get()) / 2
            local = np.array([[-1,-1,-1], [1,-1,-1], [1,1,-1], [-1,1,-1],
                              [-1,-1,1], [1,-1,1], [1,1,1], [-1,1,1]], dtype=np.float64) * half
            local_faces = np.array([[0,2,1],[0,3,2],[4,5,6],[4,6,7],[0,1,5],[0,5,4],
                                    [1,2,6],[1,6,5],[2,3,7],[2,7,6],[3,0,4],[3,4,7]])
            convex_count = 6
        elif prim.IsA(UsdGeom.Mesh):
            mesh = UsdGeom.Mesh(prim)
            if mesh.GetHoleIndicesAttr().Get():
                raise ValueError('Mesh holes are unsupported: ' + path)
            if str(mesh.GetSubdivisionSchemeAttr().Get()) != 'none':
                raise ValueError('Subdivision surface must be tessellated before baking: ' + path)
            local = np.asarray(mesh.GetPointsAttr().Get(), dtype=np.float64)
            counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get(), dtype=np.int64)
            indices = np.asarray(mesh.GetFaceVertexIndicesAttr().Get(), dtype=np.int64)
            if counts.sum() != len(indices) or (counts < 3).any() or indices.min() < 0 or indices.max() >= len(local):
                raise ValueError('Invalid face topology: ' + path)
            local_faces, cursor = [], 0
            for count in counts:
                try:
                    triangles, convex = triangulate(local, indices[cursor:cursor+count], np)
                except ValueError as exc:
                    raise ValueError(f'{path}, polygon at {cursor}: {exc}') from exc
                local_faces.extend(triangles)
                convex_count += convex
                concave_count += not convex
                cursor += count
            local_faces = np.asarray(local_faces, dtype=np.int64)
        else:
            raise ValueError('Unsupported visible primitive: ' + path + ' (' + prim.GetTypeName() + ')')
        matrix = xforms.GetLocalToWorldTransform(prim)
        world = np.array([tuple(matrix.Transform(Gf.Vec3d(*p))) for p in local]) * units
        if up == 'Y':
            world = world[:, [0, 2, 1]] * [1, -1, 1]  # rotation +90 degrees about X
        det = float(matrix.GetDeterminant())
        if abs(det) < 1e-12 or not np.isfinite(world).all():
            raise ValueError('Singular/nonfinite transform: ' + path)
        orientation_flip = str(gprim.GetOrientationAttr().Get()) == 'leftHanded'
        if orientation_flip ^ (det < 0):
            local_faces = local_faces[:, ::-1]
        tm = trimesh.Trimesh(vertices=world, faces=local_faces, process=False)
        if np.any(tm.area_faces < 1e-14):
            raise ValueError('Degenerate triangles: ' + path)
        # Repair only winding, preserving every vertex and polygon boundary. USD assets
        # sometimes author inward faces even with rightHanded orientation.
        prior = tm.faces.copy()
        trimesh.repair.fix_normals(tm, multibody=True)
        winding_repairs = int(np.count_nonzero(np.any(prior != tm.faces, axis=1)))
        if not tm.is_winding_consistent:
            raise ValueError('Inconsistent/nonmanifold winding after repair: ' + path)
        local_faces = tm.faces
        role = 'floor' if path == '/Room/Floor' else ('walkable_stair' if path.startswith(('/Room/staircase/', '/Room/stair_platform_ramp/')) else 'obstacle')
        name = prim.GetName()
        axis = (2 if path.startswith('/Room/staircase/') and name != 'platformtop' else
                1 if path.startswith('/Room/stair_platform_ramp/') and name != 'TopPlatform_40cm' else 0)
        color = gprim.GetDisplayColorAttr().Get()
        collision = prim.HasAPI(UsdPhysics.CollisionAPI)
        enabled = bool(UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get()) if collision else False
        records.append(dict(prim=path, source_type=prim.GetTypeName(), role=role,
                            min_m=world.min(axis=0).tolist(), max_m=world.max(axis=0).tolist(),
                            vertex_start=offset, vertex_count=len(world), face_start=sum(len(f) for f in faces),
                            face_count=len(local_faces), transition_axis=axis,
                            display_color=list(color[0]) if color else [.6,.6,.6],
                            original_collision_api=collision, original_collision_enabled=enabled,
                            static_collision=True, collision_added_or_enabled=not enabled,
                            negative_transform=det < 0, orientation_flip=orientation_flip,
                            winding_repaired_triangles=winding_repairs, watertight=bool(tm.is_watertight),
                            convex_polygons=int(convex_count), concave_polygons=int(concave_count)))
        vertices.append(world)
        faces.append(local_faces + offset)
        owners.extend([len(records)-1] * len(local_faces))
        offset += len(world)
    return np.concatenate(vertices).astype(np.float32), np.concatenate(faces).astype(np.int32), np.asarray(owners, dtype=np.int32), records


def make_grid(vertices, faces, owners, records, np, *, size=24.):
    border, cell = 1., .05
    n = round((size - 2*border) / cell)
    xs, ys = -size/2 + border + (np.arange(n)+.5)*cell, size/2 - border - (np.arange(n)+.5)*cell
    highest = np.full((n, n), -np.inf)
    top_face = np.full((n, n), -1, dtype=np.int32)
    triangles = vertices[faces].astype(np.float64)
    normals = np.cross(triangles[:,1]-triangles[:,0], triangles[:,2]-triangles[:,0])
    normals /= np.linalg.norm(normals, axis=1)[:,None]
    # Orthographic downward intersection of actual triangles. Vertical triangles
    # have zero projected area and do not contribute a fictitious AABB surface.
    for i, tri in enumerate(triangles):
        a, b, c = tri
        den = (b[1]-c[1])*(a[0]-c[0]) + (c[0]-b[0])*(a[1]-c[1])
        if abs(den) < 1e-12:
            continue
        cols = np.where((xs >= tri[:,0].min()-1e-7) & (xs <= tri[:,0].max()+1e-7))[0]
        rows = np.where((ys >= tri[:,1].min()-1e-7) & (ys <= tri[:,1].max()+1e-7))[0]
        if not len(cols) or not len(rows):
            continue
        x, y = xs[cols][None,:], ys[rows][:,None]
        wa = ((b[1]-c[1])*(x-c[0]) + (c[0]-b[0])*(y-c[1])) / den
        wb = ((c[1]-a[1])*(x-c[0]) + (a[0]-c[0])*(y-c[1])) / den
        wc = 1 - wa - wb
        z = wa*a[2] + wb*b[2] + wc*c[2]
        ix = np.ix_(rows, cols)
        update = (wa >= -1e-7) & (wb >= -1e-7) & (wc >= -1e-7) & (z > highest[ix] + 1e-8)
        highest[ix] = np.where(update, z, highest[ix])
        top_face[ix] = np.where(update, i, top_face[ix])
    present = top_face >= 0
    prim_index = np.full((n,n), -1, dtype=np.int32)
    prim_index[present] = owners[top_face[present]]
    roles = np.asarray([r['role'] != 'obstacle' for r in records])
    axes = np.asarray([r['transition_axis'] for r in records], dtype=np.uint8)
    walkable = present & roles[np.maximum(prim_index, 0)] & (normals[np.maximum(top_face, 0),2] >= np.cos(np.deg2rad(30)))
    transition = np.where(walkable, axes[np.maximum(prim_index,0)], 0).astype(np.uint8)
    heights = np.where(present, highest, 0).astype(np.float32)
    # A separately evaluated plane equation verifies each sampled height, including
    # sloping ramp cells. This measures agreement with geometry, not with its AABB.
    rr, cc = np.where(present)
    tri = triangles[top_face[present]]
    normal = normals[top_face[present]]
    expected = tri[:,0,2] - (normal[:,0]*(xs[cc]-tri[:,0,0]) + normal[:,1]*(ys[rr]-tri[:,0,1])) / normal[:,2]
    error = float(np.max(np.abs(expected - heights[present])))
    if error > 2e-6:
        raise ValueError('Grid/triangle surface mismatch: ' + str(error))
    return dict(heights=heights, walkable=walkable, stairs_mask=transition > 0,
                transition_axis=transition, top_prim_index=prim_index), dict(
                    full_size_m=size, border_m=border, cell_size_m=cell, shape=[n,n],
                    x_first_center_m=float(xs[0]), y_first_center_m=float(ys[0]),
                    row_direction='-Y', column_direction='+X', grid_is_cell_centered=True,
                    max_walkable_slope_degrees=30., erosion_applied=False,
                    height_triangle_max_error_m=error, visible_surface_cells=int(present.sum()),
                    walkable_cells=int(walkable.sum()), stair_cells=int((transition>0).sum()))


def verify_rays(vertices, faces, grid, params, np):
    """Independent Moller-Trumbore rays test every stair cell and other samples."""
    triangles = vertices[faces].astype(np.float64)
    a, e1, e2 = triangles[:,0], triangles[:,1]-triangles[:,0], triangles[:,2]-triangles[:,0]
    direction = np.array([0., 0., -1.])
    pv = np.cross(direction, e2)
    det = np.sum(e1 * pv, axis=1)
    valid = np.abs(det) > 1e-10
    inv = np.divide(1., det, out=np.zeros_like(det), where=valid)
    cells, other = np.argwhere(grid['stairs_mask']), np.argwhere(~grid['stairs_mask'])
    sample = np.random.default_rng(19).choice(len(other), min(512, len(other)), replace=False)
    cells = np.concatenate([cells, other[sample]])
    maximum_error = 0.
    ray_z = float(vertices[:,2].max()) + 1.
    for row, col in cells:
        origin = np.array([params['x_first_center_m'] + col*params['cell_size_m'],
                           params['y_first_center_m'] - row*params['cell_size_m'], ray_z])
        tv = origin-a
        u = np.sum(tv*pv, axis=1)*inv
        qv = np.cross(tv, e1)
        v = np.sum(qv*direction, axis=1)*inv
        distance = np.sum(e2*qv, axis=1)*inv
        hits = valid & (u >= -1e-7) & (v >= -1e-7) & (u+v <= 1+1e-7) & (distance >= 0)
        height = ray_z - distance[hits].min() if hits.any() else 0.
        maximum_error = max(maximum_error, abs(height-grid['heights'][row,col]))
    if maximum_error > 2e-6:
        raise ValueError('Independent downward ray validation failed: ' + str(maximum_error))
    return dict(algorithm='Moller-Trumbore; every stair cell plus 512 deterministic other cells',
                sample_count=len(cells), mismatch_count=0, max_height_error_m=float(maximum_error))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scene', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    bootstrap_usd()
    bake_scene(args.scene, args.output_dir)


def bake_scene(scene, output_dir, *, full_size=24., force_bypass_prims=()):
    """Bake a room, overriding climbable source stairs for avoidance profiles."""
    import numpy as np
    from pxr import Sdf, Usd, UsdGeom, UsdPhysics, UsdUtils
    scene = scene.resolve(strict=True)
    stage = Usd.Stage.Open(str(scene), load=Usd.Stage.LoadAll)
    layers, assets, unresolved = UsdUtils.ComputeAllDependencies(Sdf.AssetPath(str(scene)))
    dependencies = sorted(set([str(Path(layer.realPath).resolve()) for layer in layers if layer.realPath] + [str(Path(a).resolve()) for a in assets]))
    missing = [p for p in dependencies if not Path(p).is_file()]
    if unresolved or missing:
        raise ValueError(f'Incomplete USD composition: unresolved={list(unresolved)}, missing={missing}')
    vertices, faces, owners, records = geometry(stage, np, Usd, UsdGeom, UsdPhysics)
    forced = set(force_bypass_prims)
    for record in records:
        if record['prim'] in forced:
            record.update(role='obstacle', transition_axis=0, forced_bypass=True)
    if missing := forced.difference(r['prim'] for r in records):
        raise ValueError(f'Missing bypass geometry: {sorted(missing)}')
    grid, params = make_grid(vertices, faces, owners, records, np, size=full_size)
    out = output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / 'geometry.npz', vertices=vertices, faces=faces, face_prim_indices=owners)
    np.savez_compressed(out / 'grid.npz', **grid)
    manifest = dict(schema_version=1, source=str(scene), source_sha256=sha(scene),
                    dependencies=[dict(path=p, sha256=sha(p)) for p in dependencies],
                    unresolved_assets=[], meters_per_unit=float(UsdGeom.GetStageMetersPerUnit(stage)),
                    source_up_axis=str(UsdGeom.GetStageUpAxis(stage)), output_up_axis='Z', output_units='meters',
                    vertices=len(vertices), triangles=len(faces), geometry_count=len(records),
                    geometry=records, collision_repairs=[r['prim'] for r in records if r['collision_added_or_enabled']],
                    render_collision_share_identical_triangles=True,
                    geometry_sha256=sha(out / 'geometry.npz'), grid_sha256=sha(out / 'grid.npz'))
    stairs = [r for r in records if r['role'] == 'walkable_stair']
    metadata = dict(grid=params, source=str(scene), floor=next(r for r in records if r['role']=='floor'),
                    stairs=stairs, transition_axis_meaning={'0':'none','1':'X','2':'Y'},
                    route_authored=False, training_started=False)
    groups = {'main_staircase': [r for r in stairs if r['prim'].startswith('/Room/staircase/')],
              'main_flight_L': [r for r in stairs if r['prim'].split('/')[-1] in ('L1','L2','L3')],
              'main_flight_R': [r for r in stairs if r['prim'].split('/')[-1] in ('R1','R2','R3')],
              'step_platform_ramp': [r for r in stairs if r['prim'].startswith('/Room/stair_platform_ramp/')]}
    metadata['stair_groups'] = {name: dict(prims=[r['prim'] for r in group],
        min_m=np.min([r['min_m'] for r in group], axis=0).tolist(),
        max_m=np.max([r['max_m'] for r in group], axis=0).tolist()) for name, group in groups.items() if group}
    validation = dict(source_assets_complete=True, unresolved_assets=[],
                      all_primitives_watertight=all(r['watertight'] for r in records),
                      winding_repairs=sum(r['winding_repaired_triangles'] for r in records),
                      grid_triangle_max_error_m=params['height_triangle_max_error_m'],
                      surface_method='highest actual triangle intersection at each XY cell center',
                      unsupported_geometry_found=False, grid_erosion_applied=False,
                      independent_ray_validation=verify_rays(vertices, faces, grid, params, np),
                      walkable_prim_surfaces=[])
    for i, record in enumerate(records):
        mask = (grid['top_prim_index'] == i) & grid['walkable']
        if record['role'] != 'obstacle':
            values = grid['heights'][mask]
            validation['walkable_prim_surfaces'].append(dict(prim=record['prim'], cells=int(mask.sum()),
                stair_cells=int(grid['stairs_mask'][mask].sum()),
                min_height_m=float(values.min()) if len(values) else None,
                max_height_m=float(values.max()) if len(values) else None))
    for name, obj in [('manifest',manifest), ('metadata', metadata), ('validation', validation)]:
        (out / (name + '.json')).write_text(json.dumps(obj, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(dict(output_dir=str(out), geometry_count=len(records), triangles=len(faces),
                         collision_repairs=len(manifest['collision_repairs']), **params), ensure_ascii=False))


if __name__ == '__main__':
    main()
