"""The outline of a set of points, as a polygon ring.

:class:`ConcaveHull` triangulates the points, drops the triangles that span a gap, and walks the edge of what is
left. The result is a plain `(M, 2)` array of vertices - the shape :meth:`~pointclouds.points.PointCloud.clip`
takes as a polygon - so no geometry library is needed. Turning it into a pyramids `FeatureCollection` is
:func:`pointclouds.convert.boundary_to_feature_collection`.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from pointclouds.ops.triangulate import Triangulator
from pointclouds.records import PointRecords

__all__ = ["ConcaveHull"]


@dataclass(frozen=True)
class ConcaveHull:
    """Finds the outer boundary of a set of points.

    Attributes:
        max_edge: how far apart, in x/y, two points may be and still be joined across. It decides how closely
            the outline follows the points: two to three times the point spacing traces bays and corners, and a
            larger value smooths over them. `None` joins everything, which gives the convex hull.

    Examples:
        - The convex hull of a square with a point in the middle is the square:
            ```python
            >>> import numpy as np
            >>> from pointclouds.records import PointRecords
            >>> x, y = np.array([0.0, 2.0, 2.0, 0.0, 1.0]), np.array([0.0, 0.0, 2.0, 2.0, 1.0])
            >>> ring = ConcaveHull().ring(PointRecords(x, y, np.zeros(5)))
            >>> sorted(map(tuple, ring.tolist()))
            [(0.0, 0.0), (0.0, 2.0), (2.0, 0.0), (2.0, 2.0)]

            ```
    """

    max_edge: float | None = None

    def ring(self, records: PointRecords) -> np.ndarray:
        """Trace the outer boundary of a table of points.

        Args:
            records: the points to outline.

        Returns:
            An `(M, 2)` array of `(x, y)` vertices, counter-clockwise, without repeating the first one at the end.
            Every vertex is one of the points. When the points fall into several separate parts the ring is that
            of the part whose outline encloses the largest area; parts that meet only at a single point count as
            separate. Holes are not reported. The order of the points makes no difference.

        Raises:
            ValueError: when the points cannot be triangulated (see
                :meth:`~pointclouds.ops.triangulate.Triangulator.triangulate`), `max_edge` is not positive, or
                it is smaller than the point spacing, so that no triangle is left to outline.

        Examples:
            - The outline follows a notch that the convex hull bridges:
                ```python
                >>> import numpy as np
                >>> from pointclouds.records import PointRecords
                >>> x, y = (axis.ravel() for axis in np.meshgrid(np.arange(5.0), np.arange(5.0)))
                >>> notch = (x == 2) & (y > 1)
                >>> records = PointRecords(x[~notch], y[~notch], np.zeros(22))
                >>> len(ConcaveHull(max_edge=1.5).ring(records)) > len(ConcaveHull().ring(records))
                True

                ```
        """
        mesh = Triangulator(max_edge=self.max_edge).triangulate(records)
        if len(mesh.faces) == 0:
            raise ValueError(
                f"max_edge={self.max_edge!r} is smaller than the spacing of the points, so nothing joins them; "
                "use a larger value"
            )
        xy = mesh.vertices[:, :2]
        origin = xy.min(axis=0)  # not the mean, whose rounding follows the order of the points
        rings = [loop for walk in _boundary_walks(mesh.faces) for loop in _simple_loops(walk)]
        # Outer rings run counter-clockwise (positive area) and holes clockwise, because every face does.
        areas = [_signed_area(xy[ring] - origin) for ring in rings]
        return xy[rings[int(np.argmax(areas))]]


def _outer_edges(faces: np.ndarray) -> np.ndarray:
    """Return the directed edges that belong to exactly one face, as an `(E, 2)` array of vertex indices.

    Two neighbouring counter-clockwise faces run along their shared edge in opposite directions, so an edge is on
    the boundary exactly when its reverse is absent.

    Args:
        faces: `(F, 3)` vertex indices, each face counter-clockwise.

    Returns:
        The boundary edges, directed so that the mesh lies to their left.
    """
    edges = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    size = int(faces.max()) + 1
    forward = edges[:, 0] * size + edges[:, 1]
    backward = edges[:, 1] * size + edges[:, 0]
    return edges[~np.isin(forward, backward)]


def _boundary_walks(faces: np.ndarray) -> list[list[int]]:
    """Walk the boundary of a mesh, each connected stretch of it once.

    Along a stretch every vertex has one way out. Where parts of the mesh touch at a single point that vertex has
    several, and the walk leaves along the edge that bounds the same fan of faces it arrived on. So it never
    crosses from one part to another, and the result depends on the mesh and not on the order of its faces.

    Args:
        faces: `(F, 3)` vertex indices, each face counter-clockwise.

    Returns:
        The closed walks, each a list of vertex indices without the first repeated. A part that closes on itself
        at a point passes that vertex twice.
    """
    edges = [(start, end) for start, end in _outer_edges(faces).tolist()]
    ways_out: dict[int, list[int]] = {}
    for start, end in edges:
        ways_out.setdefault(start, []).append(end)

    # Only the faces around a shared vertex are needed to choose there, and shared vertices are few.
    shared = [vertex for vertex, ends in ways_out.items() if len(ends) > 1]
    opposite: dict[tuple[int, int], int] = {}
    for a, b, c in faces[np.isin(faces, shared).any(axis=1)].tolist():
        opposite.update({(a, b): c, (b, c): a, (c, a): b})

    walks: list[list[int]] = []
    unused = set(edges)
    for edge in edges:
        walk: list[int] = []
        while edge in unused:
            unused.remove(edge)
            start, vertex = edge
            walk.append(start)
            following = ways_out[vertex][0]
            if len(ways_out[vertex]) > 1:
                # Turn through the fan, face by face, until an edge that no other face shares.
                following = opposite[edge]
                while (following, vertex) in opposite:
                    following = opposite[following, vertex]
            edge = (vertex, following)
        if walk:
            walks.append(walk)
    return walks


def _simple_loops(walk: list[int]) -> list[list[int]]:
    """Split a closed walk wherever it passes a vertex a second time.

    Args:
        walk: vertex indices of a closed walk, without the first repeated.

    Returns:
        Closed loops that together use the same edges, none of which visits a vertex twice.
    """
    loops: list[list[int]] = []
    path: list[int] = []
    position: dict[int, int] = {}
    for vertex in walk:
        if vertex in position:
            start = position[vertex]
            loops.append(path[start:])
            for closed in path[start:]:
                del position[closed]
            del path[start:]
        position[vertex] = len(path)
        path.append(vertex)
    return [*loops, path]


def _signed_area(ring: np.ndarray) -> float:
    """Return a ring's area by the shoelace formula: positive when counter-clockwise, negative when clockwise."""
    x, y = ring[:, 0], ring[:, 1]
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))
