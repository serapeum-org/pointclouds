"""Spatial value objects: the extent of a cloud, a raster grid, and the surface a cloud is gridded to.

These are the small, immutable types the rest of the package passes around instead of loose tuples and runs of
positional arguments. Each one owns its data and the handful of operations that follow from it, so a rule such as
"a bounding box is four finite numbers with min <= max" or "row 0 is the northernmost" lives in one place.

- :class:`BBox` - a validated 2-D extent `(xmin, ymin, xmax, ymax)`.

They are value objects handed across the package and, through :mod:`pointclouds.convert`, to pyramids. They do not
grow raster or vector operations: raster algebra, resampling and writing belong to pyramids' `Dataset`.

Pure NumPy. This module imports nothing from the engine or facade layers, so every one of them may import it.
"""

from __future__ import annotations

import math
from collections.abc import Iterator, Sequence
from dataclasses import dataclass

import numpy as np

__all__ = ["BBox"]


@dataclass(frozen=True)
class BBox:
    """A validated, axis-aligned 2-D extent in the cloud's CRS.

    The four corners are checked once, on construction, so a `BBox` that exists is always usable: its corners are
    finite and neither axis is inverted. A zero-width or zero-height box is allowed - it is what a point query
    uses.

    It iterates as `(xmin, ymin, xmax, ymax)`, so it unpacks and converts to a tuple like the 4-tuple it replaces.

    Attributes:
        xmin: the western edge.
        ymin: the southern edge.
        xmax: the eastern edge.
        ymax: the northern edge.

    Examples:
        - Build one and read it back as a tuple:
            ```python
            >>> box = BBox(0, 0, 10, 5)
            >>> tuple(box)
            (0.0, 0.0, 10.0, 5.0)
            >>> box.width, box.height
            (10.0, 5.0)

            ```
        - An inverted box is refused when it is built, not when it is first used:
            ```python
            >>> BBox(10, 0, 0, 5)
            Traceback (most recent call last):
                ...
            ValueError: bbox is inverted: (xmin, ymin, xmax, ymax) = (10.0, 0.0, 0.0, 5.0)

            ```
        - So is a non-finite corner, which would otherwise slip past an inversion test:
            ```python
            >>> BBox(float("nan"), 0, 1, 1)
            Traceback (most recent call last):
                ...
            ValueError: bbox corners must be finite; got (xmin, ymin, xmax, ymax) = (nan, 0.0, 1.0, 1.0)

            ```
    """

    xmin: float
    ymin: float
    xmax: float
    ymax: float

    def __post_init__(self) -> None:
        """Convert the corners to floats and reject a box that is not finite or is inverted.

        Raises:
            ValueError: when a corner is `NaN` or infinite, or when `xmin > xmax` or `ymin > ymax`.
        """
        corners = tuple(float(value) for value in (self.xmin, self.ymin, self.xmax, self.ymax))
        # nan slips the inversion test below (nan > nan is False), so reject non-finite corners explicitly first.
        if not all(math.isfinite(value) for value in corners):
            raise ValueError(f"bbox corners must be finite; got (xmin, ymin, xmax, ymax) = {corners!r}")
        xmin, ymin, xmax, ymax = corners
        if xmin > xmax or ymin > ymax:
            raise ValueError(f"bbox is inverted: (xmin, ymin, xmax, ymax) = {corners!r}")
        # The class is frozen, so the normalised floats are stored through object.__setattr__ - once, here.
        for name, value in zip(("xmin", "ymin", "xmax", "ymax"), corners, strict=True):
            object.__setattr__(self, name, value)

    @classmethod
    def of(cls, value: BBox | Sequence[float]) -> BBox:
        """Coerce a box given as a `BBox` or as four numbers.

        This is what a public function calls on its `bbox` argument, so callers may keep passing a tuple.

        Args:
            value: a `BBox`, or a sequence `(xmin, ymin, xmax, ymax)`.

        Returns:
            The `BBox`. One passed in is returned as is.

        Raises:
            ValueError: when `value` does not hold exactly four numbers, holds a non-finite one, or is inverted.

        Examples:
            - A tuple and a `BBox` are both accepted:
                ```python
                >>> BBox.of((0, 0, 2, 1)) == BBox(0, 0, 2, 1)
                True
                >>> box = BBox(0, 0, 2, 1)
                >>> BBox.of(box) is box
                True

                ```
            - The wrong number of values says how many arrived:
                ```python
                >>> BBox.of((0, 0, 1))
                Traceback (most recent call last):
                    ...
                ValueError: bbox must be (xmin, ymin, xmax, ymax); got 3 value(s): (0, 0, 1)

                ```
        """
        if isinstance(value, BBox):
            return value
        if len(value) != 4:
            raise ValueError(f"bbox must be (xmin, ymin, xmax, ymax); got {len(value)} value(s): {value!r}")
        return cls(*value)

    def __iter__(self) -> Iterator[float]:
        """Iterate over `(xmin, ymin, xmax, ymax)`, so the box unpacks like a 4-tuple."""
        return iter((self.xmin, self.ymin, self.xmax, self.ymax))

    @property
    def width(self) -> float:
        """The extent along x, `xmax - xmin`."""
        return self.xmax - self.xmin

    @property
    def height(self) -> float:
        """The extent along y, `ymax - ymin`."""
        return self.ymax - self.ymin

    def contains(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Return the mask of points inside the box, edges included.

        **Every edge is inclusive** (`xmin <= x <= xmax`), so a point exactly on a boundary is kept - which is what
        a zero-width point-query box needs. The consequence for tiling: two boxes that share an edge each contain
        the points on it, so a caller stitching adjacent tiles must de-duplicate or make its own boxes half-open.

        Args:
            x: `(N,)` x-coordinates.
            y: `(N,)` y-coordinates.

        Returns:
            `(N,)` boolean mask, `True` where the point falls within the box.

        Examples:
            - A point on an edge counts as inside:
                ```python
                >>> import numpy as np
                >>> box = BBox(4.0, -1.0, 10.0, 1.0)
                >>> box.contains(np.array([0.0, 4.0, 9.0, 11.0]), np.zeros(4)).tolist()
                [False, True, True, False]

                ```
        """
        return (x >= self.xmin) & (x <= self.xmax) & (y >= self.ymin) & (y <= self.ymax)

    def intersects(self, other: BBox | Sequence[float]) -> bool:
        """Whether this box and another share any area, edge or corner.

        Args:
            other: a `BBox`, or `(xmin, ymin, xmax, ymax)`.

        Returns:
            `True` when the two overlap; boxes that only touch along an edge count as overlapping, in keeping
            with :meth:`contains`.

        Examples:
            - Touching edges intersect; a gap does not:
                ```python
                >>> BBox(0, 0, 1, 1).intersects((1, 0, 2, 1))
                True
                >>> BBox(0, 0, 1, 1).intersects((1.5, 0, 2, 1))
                False

                ```
        """
        other = BBox.of(other)
        return not (
            self.xmax < other.xmin or self.xmin > other.xmax or self.ymax < other.ymin or self.ymin > other.ymax
        )
