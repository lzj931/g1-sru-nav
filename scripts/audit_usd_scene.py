#!/usr/bin/env python3
"""Read a USD scene and its local dependencies without launching simulation."""
from pathlib import Path
import argparse
import hashlib
import importlib.util
import json
import os
import subprocess
import sys


def bootstrap_usd():
    if importlib.util.find_spec('pxr') is not None:
        return
    base = Path(sys.prefix) / 'lib/python3.11/site-packages/isaacsim'
    libraries = sorted((base / 'extscache').glob('omni.usd.libs-*'))
    if not libraries or os.environ.get('_SRU_USD_AUDIT_BOOTSTRAPPED') == '1':
        raise RuntimeError('Run this audit with the sru-nav-2573 Python environment.')
    library = libraries[-1]
    env = os.environ.copy()
    env.pop('PYTHONHOME', None)
    env.pop('LD_PRELOAD', None)
    env['PYTHONPATH'] = str(library)
    env['LD_LIBRARY_PATH'] = ':'.join(map(str, [Path(sys.prefix) / 'lib', library / 'bin', base / 'kit']))
    env['_SRU_USD_AUDIT_BOOTSTRAPPED'] = '1'
    raise SystemExit(subprocess.call([sys.executable, str(Path(__file__).resolve()), *sys.argv[1:]], env=env))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scene', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--measured-room', type=float, nargs=2, metavar=('LENGTH_M', 'WIDTH_M'))
    args = parser.parse_args()
    bootstrap_usd()
    from pxr import Sdf, Usd, UsdGeom, UsdPhysics, UsdUtils

    scene = args.scene.resolve(strict=True)
    stage = Usd.Stage.Open(str(scene), load=Usd.Stage.LoadAll)
    if stage is None:
        raise RuntimeError('Unable to open scene: ' + str(scene))
    units = float(UsdGeom.GetStageMetersPerUnit(stage))
    layers, assets, unresolved = UsdUtils.ComputeAllDependencies(Sdf.AssetPath(str(scene)))
    references = []
    layer_data = []
    for layer in layers:
        path = Path(layer.realPath) if layer.realPath else None
        layer_data.append({'path': str(path) if path else layer.identifier,
                           'sha256': hashlib.sha256(path.read_bytes()).hexdigest() if path and path.is_file() else None,
                           'meters_per_unit_authored': layer.pseudoRoot.GetInfo('metersPerUnit')
                           if layer.pseudoRoot.HasInfo('metersPerUnit') else None})
        for reference in sorted(layer.GetExternalReferences()):
            resolved = Sdf.ComputeAssetPathRelativeToLayer(layer, reference)
            references.append({'authoring_layer': layer.identifier, 'asset': reference,
                               'resolved_path': resolved, 'exists': Path(resolved).is_file()})
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ['default', 'render', 'proxy'], useExtentsHint=False)
    geometry = []
    for prim in stage.Traverse():
        if not prim.IsA(UsdGeom.Gprim):
            continue
        bounds = cache.ComputeWorldBound(prim).ComputeAlignedRange()
        lo = [float(value) * units for value in bounds.GetMin()]
        hi = [float(value) * units for value in bounds.GetMax()]
        collision = prim.HasAPI(UsdPhysics.CollisionAPI)
        geometry.append({'prim': str(prim.GetPath()), 'type': prim.GetTypeName(),
                         'min_m': lo, 'max_m': hi, 'dimensions_m': [b-a for a,b in zip(lo,hi)],
                         'collision_api': collision,
                         'collision_enabled': bool(UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get()) if collision else False,
                         'rigid_body_api': prim.HasAPI(UsdPhysics.RigidBodyAPI),
                         'visibility': str(UsdGeom.Imageable(prim).ComputeVisibility())})
    missing = [item for item in references if not item['exists']]
    floor = next((item for item in geometry if item['prim'] == '/Room/Floor'), None)
    comparison = None
    if floor and args.measured_room:
        actual = list(args.measured_room)
        simulated = floor['dimensions_m'][:2]
        comparison = {'measured_room_m': actual, 'usd_floor_m': simulated,
                      'linear_scale_ratios': [b/a for a,b in zip(actual,simulated)],
                      'note': 'Room dimensions alone do not establish the scale of payload objects.'}
    expected_stairs = [str(prim.GetPath()) for prim in stage.Traverse()
                       if 'stair' in prim.GetName().lower() and prim.HasAuthoredPayloads()]
    empty_stairs = [path for path in expected_stairs
                    if not any(item['prim'].startswith(path + '/') for item in geometry)]
    issues = []
    if missing or unresolved:
        issues.append('Unresolved assets: composed geometry is incomplete.')
    if empty_stairs:
        issues.append('Expected stair payload contains no loaded geometry.')
    if str(UsdGeom.GetStageUpAxis(stage)) != 'Z':
        issues.append('Axis conversion to Z-up is required before task integration.')
    report = {'scene': str(scene), 'root_sha256': hashlib.sha256(scene.read_bytes()).hexdigest(),
              'usd_version': list(Usd.GetVersion()), 'meters_per_unit': units,
              'up_axis': str(UsdGeom.GetStageUpAxis(stage)), 'default_prim': str(stage.GetDefaultPrim().GetPath()),
              'layers': layer_data, 'referenced_assets': references,
              'unresolved_assets': list(unresolved), 'missing_assets': missing,
              'geometry': geometry, 'geometry_count': len(geometry),
              'empty_stair_payloads': empty_stairs, 'room_scale_comparison': comparison,
              'asset_completeness_passed': not missing and not unresolved and not empty_stairs,
              'task_integration_complete': False, 'training_started': False,
              'issues': issues,
              'remaining_task_checks': ['surface and collision agreement', 'spawn and goal validity',
                                        'walkable graph and stair direction', 'stair governor region source',
                                        'policy rollout before training']}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n')
    print(json.dumps({'report': str(args.output), 'asset_completeness_passed': report['asset_completeness_passed'],
                      'missing': [item['asset'] for item in missing],
                      'room_scale_comparison': comparison, 'geometry_count': len(geometry)}, ensure_ascii=False))
    raise SystemExit(0 if report['asset_completeness_passed'] else 2)


if __name__ == '__main__':
    main()
