"""Measure crack-face opening on a fixed triangular mesh."""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class RectangularSlot:
    """Probe the faces and root of a rectangular edge slot."""
    faces: tuple
    root_ids: np.ndarray
    root_x: float = 0.0
    half_width: float = .0075
    probe_distance: float = .05

    @classmethod
    def from_mesh(cls, xy, root_x=0.0, width=.015):
        x, y = xy.T
        mouth_x = x.min()
        half_width = width / 2
        faces = []
        for height in (-half_width, half_width):
            ids = np.flatnonzero((x <= root_x+1e-12) & np.isclose(y, height, atol=1e-12, rtol=0))
            ids = ids[np.argsort(x[ids])]
            if len(ids) < 2 or not np.allclose(x[ids[[0, -1]]], [mouth_x, root_x], atol=1e-12, rtol=0):
                raise ValueError(f'Expected two horizontal faces of the {width:g} mm edge slot')
            faces.append(ids)
        root = np.flatnonzero(np.isclose(x, root_x, atol=1e-12, rtol=0)
                              & (np.abs(y) <= half_width+1e-12))
        return cls(tuple(faces), root, root_x=root_x, half_width=half_width,
                   probe_distance=.1*(root_x-mouth_x))

    def opening(self, xy, uy):
        x = self.root_x - self.probe_distance
        lower, upper = (np.interp(x, xy[ids, 0], uy[ids]) for ids in self.faces)
        return upper - lower


@dataclass(frozen=True)
class EdgeNotch:
    tip: tuple
    lower_mouth: tuple
    upper_mouth: tuple
    face_ids: tuple

    @classmethod
    def from_mesh(cls, xy, triangles):
        # Remove the four straight outer sides from the triangle boundary.
        edges = np.concatenate([triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]])
        edges, count = np.unique(np.sort(edges, axis=1), axis=0, return_counts=True)
        boundary = edges[count == 1]
        ends = xy[boundary]
        tol = 1e-9 * np.ptp(xy, axis=0).max()
        outer = ((np.abs(ends - xy.min(0)) <= tol).all(axis=1)
                 | (np.abs(ends - xy.max(0)) <= tol).all(axis=1)).any(axis=1)
        faces = boundary[~outer]
        nodes, degree = np.unique(faces, return_counts=True)
        mouths = nodes[degree == 1]
        if (len(mouths) != 2 or (degree > 2).any()
                or np.any(np.abs(xy[mouths, 0] - xy[:, 0].min()) > tol)):
            raise ValueError('Opening requires a single edge notch at the left boundary')
        tips = nodes[xy[nodes, 0] >= xy[nodes, 0].max() - tol]
        if len(tips) != 1:
            raise ValueError('The notch must have one shared tip')
        tip = xy[tips[0]]
        lower, upper = xy[mouths[np.argsort(xy[mouths, 1])]]
        adjacent = {i: [] for i in nodes}
        for a,b in faces:
            adjacent[a].append(b)
            adjacent[b].append(a)
        paths = []
        for mouth in mouths[np.argsort(xy[mouths, 1])]:
            path = [int(mouth)]
            while path[-1] != tips[0]:
                ahead = [v for v in adjacent[path[-1]] if xy[v,0] > xy[path[-1],0]]
                if len(ahead) != 1:
                    raise ValueError('Expected a connected, x-monotone pre-notch face')
                path.append(int(ahead[0]))
            paths.append(tuple(path))
        if len(paths[0])+len(paths[1])-2 != len(faces):
            raise ValueError('Unexpected additional internal boundary')
        return cls(tuple(tip.tolist()), tuple(lower.tolist()), tuple(upper.tolist()), tuple(paths))

    @property
    def probe_distance(self):
        return 0.1 * (self.tip[0] - self.lower_mouth[0])

    def vertical_openings(self, xy, uy, distances):
        """Difference of displacements on the two faces at matched x coordinates."""
        locations = self.tip[0] - np.asarray(distances)
        values = []
        for path in self.face_ids:
            ids = list(path)
            if locations.min() < xy[ids[0],0] or locations.max() > self.tip[0]:
                raise ValueError('Opening probe is outside the pre-notch')
            values.append(np.interp(locations, xy[ids, 0], uy[ids]))
        return values[1] - values[0]

    def localized_opening(self, xy, support):
        """Near-tip vertical opening pattern that vanishes at the shared tip."""
        if support <= 0 or not np.isfinite(support):
            raise ValueError('Expected a positive, finite opening support radius')
        tx, ty = self.tip
        mouth = (np.asarray(self.lower_mouth) + self.upper_mouth) / 2
        slope = (ty - mouth[1]) / (tx - mouth[0])
        s = xy[:, 0] - tx
        normal = xy[:, 1] - ty - slope*np.minimum(s, 0)
        r = np.hypot(s, normal)
        window = np.maximum(1 - (r/support)**2, 0)**2
        return np.sign(normal) * np.sqrt(np.maximum(r - s, 0)/(2*support)) * window
