"""A draggable USD goal marker for GUI policy playback.

Create this helper only after launching Isaac Sim.  It owns no navigation or
physics state: Apply and Stop only queue requests for the playback loop.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Sequence


class InteractiveGoalMarker:
    """Own a visual goal sphere and a small panel for selecting and applying it."""

    PRIM_PATH = "/World/InteractiveGoal"

    def __init__(self, initial_world_xyz: Sequence[float]):
        self._closed = False
        self._panel_closed = False
        self._pending_request: str | None = None
        self._stage = None
        self._prim = None
        self._owns_prim = False
        self._window = None
        self._status_label = None

        try:
            # Kit modules must be imported after SimulationApp has started.
            import carb.settings
            import omni.ui as ui
            import omni.usd
            from pxr import Gf, Usd, UsdGeom

            self._settings = carb.settings.get_settings()
            self._usd_context = omni.usd.get_context()
            self._Gf, self._Usd, self._UsdGeom = Gf, Usd, UsdGeom
            self._stage = self._usd_context.get_stage()
            if self._stage is None:
                raise RuntimeError("There is no active USD stage.")
            if self._stage.GetPrimAtPath(self.PRIM_PATH):
                raise RuntimeError(f"The goal marker path already exists: {self.PRIM_PATH}")

            sphere = UsdGeom.Sphere.Define(self._stage, self.PRIM_PATH)
            self._prim = sphere.GetPrim()
            self._owns_prim = True
            radius = 0.18
            sphere.GetRadiusAttr().Set(radius)
            sphere.GetExtentAttr().Set([
                Gf.Vec3f(-radius, -radius, -radius),
                Gf.Vec3f(radius, radius, radius),
            ])
            sphere.CreateDisplayColorAttr().Set([Gf.Vec3f(1.0, 0.65, 0.0)])
            # No CollisionAPI or RigidBodyAPI: the sphere is visual only.
            self.set_position(initial_world_xyz)

            self._window = ui.Window("Interactive Navigation Goal", width=370, height=235)
            with self._window.frame:
                with ui.VStack(spacing=8):
                    ui.Label("Select Goal, drag the arrows, then Apply Goal.", word_wrap=True)
                    ui.Label("Use X/Y to move across the map. Height is snapped to terrain.", word_wrap=True)
                    with ui.HStack(spacing=6, height=32):
                        ui.Button("Select Goal", clicked_fn=self._select_goal)
                        ui.Button("Apply Goal", clicked_fn=lambda: self._queue_request("apply"))
                        ui.Button("Stop", clicked_fn=lambda: self._queue_request("stop"))
                    self._status_label = ui.Label(
                        "Ready. Dragging alone does not change the active goal.", word_wrap=True
                    )
            self._window.set_visibility_changed_fn(self._on_visibility_changed)
            self._select_goal()
        except Exception as exc:
            self.close()
            raise RuntimeError(f"Could not create the interactive goal panel: {exc}") from exc

    def pop_request(self) -> str | None:
        """Consume one queued Apply/Stop request; Stop takes priority."""
        request = self._pending_request
        self._pending_request = None
        return request

    def position_world(self) -> tuple[float, float, float]:
        """Read the marker's actual world position, including gizmo edits."""
        self._require_prim()
        transform = self._UsdGeom.Xformable(self._prim).ComputeLocalToWorldTransform(
            self._Usd.TimeCode.Default()
        )
        return self._validated_xyz(transform.ExtractTranslation())

    def set_position(self, world_xyz: Sequence[float]) -> None:
        """Place the marker after an accepted goal or reset, never during a drag."""
        self._require_prim()
        xyz = self._validated_xyz(world_xyz)
        xform = self._UsdGeom.Xformable(self._prim)
        # A gizmo may author matrix, pivot, or other ops. Reset our owned prim's
        # stack before placing it so no previous user transform is applied twice.
        xform.ClearXformOpOrder()
        for name in self._prim.GetAuthoredPropertyNames():
            if name.startswith("xformOp:"):
                self._prim.RemoveProperty(name)
        xform.AddTranslateOp().Set(self._Gf.Vec3d(*xyz))
        xform.SetResetXformStack(True)

    def set_status(self, text: str) -> None:
        """Display playback-loop feedback without changing the marker or goal."""
        if not self._closed and self._status_label is not None:
            self._status_label.text = str(text)

    def close(self) -> None:
        """Release callbacks, panel, and owned prim; safe to call more than once."""
        if self._closed:
            return
        self._closed = True
        self._pending_request = None
        self._status_label = None
        window, self._window = self._window, None
        if window is not None:
            try:
                window.set_visibility_changed_fn(None)
                window.destroy()
            except Exception:
                logging.getLogger(__name__).exception("Could not destroy the interactive goal panel.")
        if self._owns_prim and self._stage is not None:
            try:
                selection = self._usd_context.get_selection()
                selected = selection.get_selected_prim_paths()
                if self.PRIM_PATH in selected:
                    selection.set_selected_prim_paths([path for path in selected if path != self.PRIM_PATH], False)
            except Exception:
                logging.getLogger(__name__).exception("Could not clear the interactive goal selection.")
            try:
                self._stage.RemovePrim(self.PRIM_PATH)
            except Exception:
                logging.getLogger(__name__).exception("Could not remove the interactive goal marker.")
        self._owns_prim = False
        self._prim = None
        self._stage = None

    def _select_goal(self) -> None:
        self._require_prim()
        self._usd_context.get_selection().set_selected_prim_paths([self.PRIM_PATH], True)
        self._settings.set("/app/transform/operation", "move")
        self._settings.set("/app/transform/moveMode", "global")

    def _queue_request(self, request: str) -> None:
        if not self._closed and (request == "stop" or self._pending_request != "stop"):
            self._pending_request = request

    def _on_visibility_changed(self, visible: bool) -> None:
        if not visible and not self._closed and not self._panel_closed:
            self._panel_closed = True
            self._queue_request("stop")

    def _require_prim(self) -> None:
        if self._closed or self._prim is None or not self._prim.IsValid():
            raise RuntimeError("The interactive goal marker is no longer available.")

    @staticmethod
    def _validated_xyz(values: Sequence[float]) -> tuple[float, float, float]:
        xyz = tuple(float(value) for value in values)
        if len(xyz) != 3 or not all(math.isfinite(value) for value in xyz):
            raise ValueError("The goal marker position must contain three finite coordinates.")
        return xyz
