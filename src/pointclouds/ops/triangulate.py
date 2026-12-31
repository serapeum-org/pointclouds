"""Triangulate a cloud into a TIN: the points as vertices, joined by the 2-D Delaunay triangulation.

`to_grid(aggregate="tin")` fits this triangulation and samples it at cell centres. :class:`Triangulator` gives
back the triangulation itself, as a :class:`~pointclouds.geometry.Mesh`, for a caller that wants the surface
rather than a raster of it. SciPy only - no GDAL, no pyramids; handing the result to pyramids is
:func:`pointclouds.convert.mesh_to_dataset`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.spatial import Delaunay, QhullError

from pointclouds.geometry import Mesh
from pointclouds.records import PointRecords

__all__ = ["Triangulator"]


@dataclass(frozen=True)
class Triangulator:
    """Builds a triangulated irregular network (TIN) from points.

    The triangulation is computed in x/y, so the result is a 2.5-D surface: one height per location, which suits
    terrain and not an overhang.

    Attributes:
        max_edge: the longest edge, measured in x/y, a triangle may have. A triangle with a longer one is left
            out, which opens gaps where there are no points and trims the slivers along the hull. `None` keeps
            every triangle, so the mesh covers the points' convex hull.

    Examples:
        - Four corners of a square make two triangles:
            ```python
            >>> import numpy as np
            >>> from pointclouds.records import PointRecords
            >>> corners = PointRecords(np.array([0.0, 1.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0, 1.0]), np.zeros(4))
            >>> Triangulator().triangulate(corners).faces.shape
            (2, 3)

            ```
        - A limit on the edge length leaves the gap between two groups open:
            ```python
            >>> import numpy as np
            >>> from pointclouds.records import PointRecords
            >>> x = np.array([0.0, 1.0, 0.0, 9.0, 10.0, 9.0])
            >>> y = np.array([0.0, 0.0, 1.0, 0.0, 0.0, 1.0])
            >>> Triangulator(max_edge=2.0).triangulate(PointRecords(x, y, np.zeros(6))).faces.shape
            (2, 3)

            ```
    """

    max_edge: float | None = None

    def __post_init__(self) -> None:
        """Reject an edge limit no triangle could meet.

        Raises:
            ValueError: when `max_edge` is given and is not a positive, finite number.
        """
        if self.max_edge is not None and not (math.isfinite(self.max_edge) and self.max_edge > 0):
            raise ValueError(f"max_edge must be a positive, finite number; got {self.max_edge!r}")

    def triangulate(self, records: PointRecords) -> Mesh:
        """Triangulate a table of points.

        Args:
            records: the points. Of several at the same x/y the lowest is joined to its neighbours, since a 2.5-D
                surface has one height per location; the others are kept as vertices of no triangle.

        Returns:
            The mesh. Its vertices are the points in their own order, so vertex `i` is point `i`; each face is
            three vertex indices, listed counter-clockwise seen from above. The same points in another order give
            the same triangles.

        Raises:
            ValueError: when the points cannot be triangulated: fewer than three, all on one line, or a
                coordinate that is not finite.

        Examples:
            - The vertices are the points, heights included:
                ```python
                >>> import numpy as np
                >>> from pointclouds.records import PointRecords
                >>> records = PointRecords(np.array([0.0, 1, 0]), np.array([0.0, 0, 1]), np.array([5.0, 6, 7]))
                >>> mesh = Triangulator().triangulate(records)
                >>> mesh.vertices[:, 2].tolist(), sorted(mesh.faces[0].tolist())
                ([5.0, 6.0, 7.0], [0, 1, 2])

                ```
            - Of two points at one place the surface takes the lower, here point 3 and not point 0:
                ```python
                >>> import numpy as np
                >>> from pointclouds.records import PointRecords
                >>> x, y = np.array([0.0, 1, 0, 0]), np.array([0.0, 0, 1, 0])
                >>> records = PointRecords(x, y, np.array([8.0, 6, 7, 5]))
                >>> sorted(Triangulator().triangulate(records).faces[0].tolist())
                [1, 2, 3]

                ```
        """
        xy = np.column_stack([records.x, records.y])
        if not np.isfinite(xy).all():
            raise ValueError("cannot triangulate points whose x or y is not finite")
        if len(xy) < 3:
            raise ValueError(f"cannot triangulate {len(xy)} point(s); a triangle needs three")
        # Moved to the origin first: projected coordinates are in the hundreds of thousands, and the differences
        # that decide a triangulation are better conditioned around zero.
        xy = xy - xy.min(axis=0)
        # Points on a regular grid lie four to a circle, where either diagonal is a valid triangulation and Qhull
        # picks one by the order of its input. Handing it the points sorted makes the choice depend on where they
        # are and not on how the file listed them; the faces are then numbered back to the caller's order.
        order = np.lexsort((records.z, xy[:, 1], xy[:, 0]))
        # Sorted by height last, the first point at each place is its lowest. Only that one goes in: given several,
        # Qhull keeps one of its own choosing.
        order = order[np.concatenate([[True], (np.diff(xy[order], axis=0) != 0).any(axis=1)])]
        try:
            faces = order[Delaunay(xy[order]).simplices]
        except QhullError:
            raise ValueError("cannot triangulate points that all lie on one line") from None

        a, b, c = (xy[faces[:, corner]] for corner in range(3))
        doubled_area = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
        keep = doubled_area > 0  # SciPy orients 2-D simplices counter-clockwise; this drops the zero-area slivers
        if self.max_edge is not None:
            edges = np.stack([np.linalg.norm(p - q, axis=1) for p, q in ((a, b), (b, c), (c, a))])
            keep &= edges.max(axis=0) <= self.max_edge
        return Mesh(records.stack(), faces[keep], records.crs)
