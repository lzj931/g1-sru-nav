"""Small, self-contained pedestrian meshes for the static spread4 room bake."""
from math import cos, pi, sin
from pathlib import Path


class _Part:
    """Batch closed, tapered sections of one colour into a single USD mesh."""

    def __init__(self):
        self.points = []
        self.triangles = []

    def loft(self, sides, rings):
        # Rings go from the ground up. Each one specifies centre x/y/z, radii
        # along x/y and, optionally, height change towards the front (+X).
        first = len(self.points)
        for x, y, z, rx, ry, *tilt in rings:
            for i in range(sides):
                angle = i * 2 * pi / sides
                self.points.append((x + rx * cos(angle), y + ry * sin(angle),
                                    z + (tilt[0] if tilt else 0) * cos(angle)))
        last = len(self.points) - sides
        for i in range(1, sides - 1):
            self.triangles.append((first, first + i + 1, first + i))
            self.triangles.append((last, last + i, last + i + 1))
        for base in range(first, last, sides):
            for i in range(sides):
                a, b = base + i, base + (i + 1) % sides
                self.triangles.extend(((a, b, b + sides), (a, b + sides, a + sides)))


def _figure(stride):
    top, pants, skin, dark = (_Part() for _ in range(4))
    # Centre the complete footprint (including the toes) at the asset origin.
    hip = -0.048
    neck = hip + (0.053 if stride else 0.012)
    top.loft(8, [
        (hip, 0, 0.890, 0.127, 0.180),
        (hip, 0, 1.060, 0.111, 0.162),
        (neck, 0, 1.275, 0.128, 0.190),
        (neck, 0, 1.383, 0.103, 0.214),
        (neck, 0, 1.433, 0.074, 0.080),
    ])
    for side in (-1, 1):
        # The arm on the same side as the forward foot swings backwards.
        step = side if stride else 0
        leg_y = side * (0.084 if stride else 0.110)
        ankle = hip + 0.210 * step
        dark.loft(6, [
            (ankle + 0.048, leg_y, 0.000, 0.130, 0.071),
            (ankle + 0.038, leg_y, 0.095, 0.121, 0.068, -0.051),
        ])
        pants.loft(6, [
            (ankle, leg_y, 0.077, 0.066, 0.065),
            (hip + 0.025 + 0.100 * step, leg_y, 0.486, 0.078, 0.076),
            (hip + 0.042 * step, side * 0.085, 0.760, 0.096, 0.099),
            (hip, side * 0.071, 0.955, 0.111, 0.110),
        ])
        wrist = neck + 0.048 - 0.227 * step
        cuff = 0.928 if stride else 0.877
        top.loft(5, [
            (wrist, side * 0.236, cuff, 0.046, 0.042),
            (neck - 0.029 - 0.109 * step, side * 0.223, 1.116, 0.062, 0.057),
            (neck, side * 0.191, 1.340, 0.078, 0.070),
            (neck, side * 0.176, 1.395, 0.046, 0.040),
        ])
        skin.loft(5, [
            (wrist + 0.031 - 0.044 * step, side * 0.230, cuff - 0.140, 0.036, 0.027),
            (wrist, side * 0.236, cuff + 0.012, 0.043, 0.032),
        ])

    # A tapered jaw, forehead and sloping hairline distinguish the facing side.
    skin.loft(6, [
        (neck, 0, 1.402, 0.058, 0.063),
        (neck, 0, 1.482, 0.054, 0.062),
        (neck + 0.038, 0, 1.510, 0.084, 0.080),
        (neck + 0.024, 0, 1.583, 0.111, 0.103),
        (neck + 0.015, 0, 1.667, 0.088, 0.095),
    ])
    dark.loft(6, [
        (neck + 0.007, 0, 1.584, 0.116, 0.110, 0.061),
        (neck + 0.010, 0, 1.685, 0.106, 0.104, 0.014),
        (neck + 0.003, 0, 1.720, 0.052, 0.058),
    ])
    return [
        ('Jacket', top, (0.84, 0.260, 0.055) if stride else (0.040, 0.425, 0.495)),
        ('Trousers', pants, (0.066, 0.105, 0.172)),
        ('HeadAndHands', skin, (0.68, 0.357, 0.199) if stride else (0.87, 0.534, 0.315)),
        ('HairAndShoes', dark, (0.034, 0.026, 0.029)),
    ]


def author_people(source_dir: Path):
    """Write two static Z-up, +X-facing pedestrians in metres, with soles at z=0."""
    from pxr import Usd, UsdGeom, UsdPhysics

    source_dir.mkdir(parents=True, exist_ok=True)
    for pose in ('standing', 'stride'):
        stage = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, '/Pedestrian').GetPrim())
        for name, part, colour in _figure(pose == 'stride'):
            mesh = UsdGeom.Mesh.Define(stage, '/Pedestrian/' + name)
            mesh.CreatePointsAttr(part.points)
            mesh.CreateExtentAttr([tuple(min(axis) for axis in zip(*part.points)),
                                   tuple(max(axis) for axis in zip(*part.points))])
            mesh.CreateFaceVertexCountsAttr([3] * len(part.triangles))
            mesh.CreateFaceVertexIndicesAttr([i for face in part.triangles for i in face])
            mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
            mesh.CreateDisplayColorAttr([colour])
            UsdPhysics.CollisionAPI.Apply(mesh.GetPrim()).CreateCollisionEnabledAttr(True)
        stage.GetRootLayer().Export(str(source_dir / f'pedestrian_{pose}.usda'))
