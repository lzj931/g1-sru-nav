"""Clearance-weighted paths for the flat spread4e room, computed only at reset."""

from __future__ import annotations

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components, dijkstra


def _room_clearance(engine):
    """Distance to every projected obstacle, including walls, high furniture and steps."""
    polygons = engine.metadata[0].get("obstacle_polygons")
    if not polygons:
        raise ValueError("Guided room navigation requires complete obstacle footprints.")
    rows, cols = engine._safe[0].shape
    x = engine.cell_xy(np.column_stack((np.zeros(cols), np.arange(cols))))[:, 0]
    y = engine.cell_xy(np.column_stack((np.arange(rows), np.zeros(rows))))[:, 1]
    distance_sq = np.full((rows, cols), np.inf)
    # All spread4e footprints are axis-aligned boxes. Their bounds also enclose
    # any future rotated footprint conservatively, including thin obstacles.
    for obstacle in polygons:
        lo, hi = obstacle["bounds_xy"]
        dx = np.maximum(0, np.maximum(lo[0] - x, x - hi[0]))
        dy = np.maximum(0, np.maximum(lo[1] - y, y - hi[1]))
        np.minimum(distance_sq, dy[:, None] ** 2 + dx ** 2, out=distance_sq)
    return np.sqrt(distance_sq)


class GuidedRoomPlanner:
    """Keep weighted route costs separate from the metric geodesic fields."""

    def __init__(self, engine, clearance_m):
        reserve = clearance_m + engine.cell_size / np.sqrt(2)
        if not 0 < clearance_m < reserve < 0.80:
            raise ValueError("Guided clearance including the cell radius must be below 0.80 m.")
        distance = _room_clearance(engine)
        valid = engine._safe[0] & (distance >= reserve)
        if not valid.any():
            raise ValueError("No floor cells remain at the requested guided clearance.")
        self._nodes = np.full(valid.shape, -1, dtype=np.int32)
        self._nodes[valid] = np.arange(valid.sum())
        self._xy = engine.cell_xy(np.argwhere(valid))
        self._slack = distance[valid] - reserve
        weights = 1.0 + 1.5 * np.clip(1.0 - self._slack / (0.80 - reserve), 0., 1.) ** 2

        # Keep both cardinal transitions of every diagonal legal. A corner
        # between touching obstacles must never become a shortcut.
        horizontal, vertical = engine._edges[0]
        across = horizontal & valid[:, :-1] & valid[:, 1:]
        down = vertical & valid[:-1] & valid[1:]
        diagonal = across[:-1] & across[1:] & down[:, :-1] & down[:, 1:]
        ids = self._nodes
        edges = (
            (ids[:, :-1][across], ids[:, 1:][across], 1.),
            (ids[:-1][down], ids[1:][down], 1.),
            (ids[:-1, :-1][diagonal], ids[1:, 1:][diagonal], np.sqrt(2)),
            (ids[:-1, 1:][diagonal], ids[1:, :-1][diagonal], np.sqrt(2)),
        )
        sources = np.concatenate([a for a, _, _ in edges])
        targets = np.concatenate([b for _, b, _ in edges])
        costs = np.concatenate([step * engine.cell_size * (weights[a] + weights[b]) * 0.5
                                for a, b, step in edges])
        graph = csr_matrix((costs, (sources, targets)), shape=(len(weights), len(weights)))
        self._graph = graph + graph.T
        # Both independent endpoint samples must belong to the same component.
        _, labels = connected_components(self._graph, directed=False)
        self.endpoint_mask = valid.copy()
        self.endpoint_mask[valid] = labels == np.bincount(labels).argmax()
        self._predecessors = {}

    def plan(self, start_ij, goal_ij):
        start, goal = (int(self._nodes[tuple(cell)]) for cell in (start_ij, goal_ij))
        if start < 0 or goal < 0:
            raise ValueError("Guided path endpoint violates the requested clearance.")
        if goal not in self._predecessors:
            _, previous = dijkstra(self._graph, indices=goal, return_predecessors=True)
            # The right-hand goal strip has 328 rows. Cache only predecessors
            # on traversable cells, never a second dense field per environment.
            if len(self._predecessors) >= 384:
                self._predecessors.pop(next(iter(self._predecessors)))
            self._predecessors[goal] = previous
        previous = self._predecessors[goal]
        nodes = [start]
        while nodes[-1] != goal:
            nxt = int(previous[nodes[-1]])
            if nxt < 0:
                raise ValueError("Guided path endpoints are disconnected at the requested clearance.")
            nodes.append(nxt)
        return self._simplify(np.asarray(nodes))

    def _simplify(self, nodes):
        """Bound both geometric deviation and loss of clearance on each shortcut."""
        xy, slack = self._xy[nodes], self._slack[nodes]
        keep = np.zeros(len(xy), dtype=bool)
        keep[[0, -1]] = True
        pending = [(0, len(xy) - 1)]
        while pending:
            i, j = pending.pop()
            if j <= i + 1:
                continue
            delta = xy[j] - xy[i]
            offsets = xy[i + 1:j] - xy[i]
            t = np.clip((offsets @ delta) / (delta @ delta), 0., 1.)
            deviations = np.linalg.norm(offsets - t[:, None] * delta, axis=1)
            # Projected neighbours on the shortcut remain at most one cell
            # diagonal apart. The half-diagonal reserve covers the space between
            # them. Cap deviation even in open space to retain the soft detour.
            if deviations.max() <= 0.075 and np.all(deviations <= slack[i + 1:j]):
                continue
            k = i + 1 + int(deviations.argmax())
            keep[k] = True
            pending.extend(((i, k), (k, j)))
        return xy[keep]
