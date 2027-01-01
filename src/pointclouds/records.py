"""The point table: coordinates and attributes held as parallel arrays, with the CRS they are in.

:class:`PointRecords` is the data a point cloud is made of. Index `i` selects the i-th point across every array -
`x[i]`, `y[i]`, `z[i]` and `attributes[name][i]` all describe the same point - and this class is the one owner of
that alignment: every operation that removes, reorders or adds points goes through a method here, so no caller
ever subsets one array and forgets another.

Three rules define the table:

- **An attribute that is not there is not stored.** There is no placeholder for a dimension a cloud does not
  carry; `name in records` is the test.
- **An empty table keeps its columns.** Selecting no points leaves zero rows, not zero columns: the result still
  knows which attributes it has and what dtype each is, so the next operation in line keeps working.
- **The CRS belongs to the table.** Subsetting and adding columns keep it; concatenating tables resolves it;
  replacing the coordinates may replace it.

A table is treated as a value: its methods return a new table and leave the original alone. The arrays inside are
shared where that is safe (adding a column does not copy the others), so editing an array *in place* reaches every
table that shares it - copy first if that matters.

This module sits below the engines and the :class:`~pointclouds.points.PointCloud` facade. It imports the schema,
the geometry types and the spatial index, and nothing above them.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

import numpy as np
from pyproj import CRS

from pointclouds._crs import as_crs, same_crs
from pointclouds.errors import MissingDimensionError, MissingExtraError, UnknownDimensionError
from pointclouds.geometry import BBox
from pointclouds.index import SpatialIndex
from pointclouds.schema import STANDARD

if TYPE_CHECKING:
    import pandas as pd

#: How one value of several is labelled in a data frame, such as `rotation[3]`.
_PART = re.compile(r"(.+)\[(\d+(?:,\d+)*)\]")

__all__ = ["PointRecords"]

#: The coordinate dimensions. Every table has them, so they are never an "attribute" and never absent.
_COORDINATES = ("x", "y", "z")


#: Stands for "leave it as it is", where `None` already means something.
_SAME: Any = object()


class PointRecords:
    """A table of points: `x`, `y`, `z`, any number of attribute columns, and a CRS.

    Attributes are given by name. A standard dimension (`intensity`, `classification`, `gps_time`, ...) is cast to
    its canonical dtype; any other name is kept as an extra dimension of its own dtype, and may be a vector column
    of shape `(N, k)`.

    Examples:
        - Build a table and read it back:
            ```python
            >>> import numpy as np
            >>> records = PointRecords(
            ...     x=np.arange(3.0), y=np.zeros(3), z=np.array([1.0, 2.0, 3.0]),
            ...     attributes={"classification": [2, 2, 5]}, crs="EPSG:28992",
            ... )
            >>> len(records), records.names
            (3, ('x', 'y', 'z', 'classification'))
            >>> records.column("classification").dtype
            dtype('uint8')
            >>> records.crs.to_epsg()
            28992

            ```
        - Subsetting keeps every array in step:
            ```python
            >>> import numpy as np
            >>> records = PointRecords(np.arange(3.0), np.zeros(3), np.zeros(3), {"classification": [2, 2, 5]})
            >>> ground = records.take(records.column("classification") == 2)
            >>> ground.x.tolist(), ground.column("classification").tolist()
            ([0.0, 1.0], [2, 2])

            ```
        - An empty selection still has its columns:
            ```python
            >>> import numpy as np
            >>> records = PointRecords(np.arange(3.0), np.zeros(3), np.zeros(3), {"classification": [2, 2, 5]})
            >>> nothing = records.take(records.x > 99)
            >>> len(nothing), "classification" in nothing, nothing.column("classification").dtype
            (0, True, dtype('uint8'))

            ```
    """

    __slots__ = ("_attributes", "_crs", "_index", "_x", "_y", "_z")

    def __init__(
        self,
        x: Any,
        y: Any,
        z: Any,
        attributes: Mapping[str, Any] | None = None,
        *,
        crs: CRS | str | int | None = None,
        cast: bool = True,
    ) -> None:
        """Build a table, checking that every array has one value per point.

        Args:
            x: `(N,)` x-coordinates.
            y: `(N,)` y-coordinates.
            z: `(N,)` z-coordinates.
            attributes: a mapping of dimension name to array. Names are lower-cased. A value of `None` means "not
                given" and is skipped. While the table has points, a zero-length array also means "absent" and is
                skipped - that is how the readers mark a dimension a file does not declare. In a table with no
                points every array is zero-length, so each one given is kept as an (empty) column.
            crs: the CRS the coordinates are in, as a :class:`pyproj.CRS` or anything it accepts, or `None`.
            cast: when `True` (the default) a standard dimension is cast to its canonical dtype. `False` keeps
                every array's own dtype, for a writer that must hand values to the file format unchanged.

        Raises:
            ValueError: when `x`, `y` and `z` do not share a length, or an attribute has neither zero rows nor
                exactly one row per point.
        """
        self._x = np.asarray(x, dtype=np.float64)
        self._y = np.asarray(y, dtype=np.float64)
        self._z = np.asarray(z, dtype=np.float64)
        n = len(self._x)
        if not (len(self._y) == n and len(self._z) == n):
            raise ValueError(f"x/y/z must share a length; got {len(self._x)}, {len(self._y)}, {len(self._z)}")

        self._attributes: dict[str, np.ndarray] = {}
        for name, given in (attributes or {}).items():
            if given is None:
                continue
            key = name.lower()
            # A bare scalar is one value, so it becomes a one-row column: right for a single point, and refused
            # below for any other count. Length is the first axis, so a vector column is checked on N, not N*k.
            values = np.atleast_1d(STANDARD.cast(key, given) if cast else np.asarray(given))
            count = values.shape[0]
            if values.size == 0 and n:
                continue  # absent: a table with points has no use for a zero-length array
            if values.size and count != n:
                raise ValueError(f"{name} has length {count}, expected 0 or {n}")
            self._attributes[key] = values
        self._crs = as_crs(crs)
        self._index: dict[int, SpatialIndex] = {}

    @classmethod
    def _trusted(
        cls,
        x: np.ndarray,
        y: np.ndarray,
        z: np.ndarray,
        attributes: dict[str, np.ndarray],
        crs: CRS | None,
    ) -> PointRecords:
        """Build a table from arrays already known to be aligned, cast and keyed by canonical name.

        The methods of this class produce such arrays from a table that was validated when it was built, so
        validating again would only cost time. Nothing outside this class should call it.

        Args:
            x: `(N,)` float64 x-coordinates.
            y: `(N,)` float64 y-coordinates.
            z: `(N,)` float64 z-coordinates.
            attributes: lower-case name to array, each with `N` rows. The dict is adopted, not copied.
            crs: the CRS, already a :class:`pyproj.CRS` or `None`.

        Returns:
            The table.
        """
        records = cls.__new__(cls)
        records._x, records._y, records._z = x, y, z
        records._attributes = attributes
        records._crs = crs
        records._index = {}
        return records

    # ------------------------------------------------------------------ what the table holds

    @property
    def x(self) -> np.ndarray:
        """`(N,)` float64 x-coordinates."""
        return self._x

    @property
    def y(self) -> np.ndarray:
        """`(N,)` float64 y-coordinates."""
        return self._y

    @property
    def z(self) -> np.ndarray:
        """`(N,)` float64 z-coordinates."""
        return self._z

    @property
    def crs(self) -> CRS | None:
        """The CRS the coordinates are in, or `None` when no SRS is known."""
        return self._crs

    @property
    def attributes(self) -> Mapping[str, np.ndarray]:
        """The attribute columns by name, as a read-only mapping.

        Only the attributes the table carries are in it. The mapping cannot be edited; the arrays inside are the
        table's own, so editing one in place does change the table.

        Examples:
            - The mapping is read-only:
                ```python
                >>> import numpy as np
                >>> records = PointRecords(np.zeros(2), np.zeros(2), np.zeros(2), {"intensity": [7, 8]})
                >>> list(records.attributes)
                ['intensity']
                >>> records.attributes["red"] = np.zeros(2)
                Traceback (most recent call last):
                    ...
                TypeError: 'mappingproxy' object does not support item assignment

                ```
        """
        return MappingProxyType(self._attributes)

    @property
    def names(self) -> tuple[str, ...]:
        """Every column name: the coordinates, then the attributes in the order they are held."""
        return (*_COORDINATES, *self._attributes)

    def __len__(self) -> int:
        """How many points the table holds."""
        return int(self._x.shape[0])

    def __contains__(self, name: object) -> bool:
        """Whether the table has a column called `name`, in any case. The coordinates always count."""
        if not isinstance(name, str):
            return False
        key = name.lower()
        return key in _COORDINATES or key in self._attributes

    def __repr__(self) -> str:
        """Describe the table by its size, columns and CRS."""
        crs = self._crs.to_string() if self._crs is not None else None
        return f"PointRecords(count={len(self)}, columns={list(self.names)}, crs={crs!r})"

    def column(self, name: str) -> np.ndarray:
        """Return the array of one column.

        Args:
            name: `x`, `y`, `z` or an attribute name, in any case.

        Returns:
            The table's own array for that column (not a copy).

        Raises:
            MissingDimensionError: when `name` is a standard dimension this table does not carry. It is also a
                `ValueError`.
            UnknownDimensionError: when `name` is neither a column of this table nor a standard dimension. It is
                also a `KeyError`.

        Examples:
            - The two ways a column can be unavailable are told apart:
                ```python
                >>> import numpy as np
                >>> records = PointRecords(np.zeros(1), np.zeros(1), np.zeros(1))
                >>> records.column("intensity")
                Traceback (most recent call last):
                    ...
                pointclouds.errors.MissingDimensionError: this cloud carries no intensity data
                >>> records.column("elevation")
                Traceback (most recent call last):
                    ...
                pointclouds.errors.UnknownDimensionError: "unknown dimension 'elevation'; this cloud holds ['x', \
'y', 'z']"

                ```
        """
        key = name.lower()
        if key in _COORDINATES:
            return getattr(self, f"_{key}")
        if key in self._attributes:
            return self._attributes[key]
        if key in STANDARD:
            raise MissingDimensionError(f"this cloud carries no {key} data")
        raise UnknownDimensionError(f"unknown dimension {name!r}; this cloud holds {sorted(self.names)}")

    def get(self, name: str) -> np.ndarray:
        """Return a column's array, or a zero-length placeholder when the table does not carry it.

        This is the lenient counterpart of :meth:`column`, for code that treats "absent" as "empty".

        Args:
            name: `x`, `y`, `z` or an attribute name, in any case.

        Returns:
            The column's array, or a `(0,)` array of the dimension's canonical dtype (`float64` for a name that is
            not a standard dimension).

        Examples:
            - An absent attribute reads as an empty array of the right dtype:
                ```python
                >>> import numpy as np
                >>> records = PointRecords(np.zeros(2), np.zeros(2), np.zeros(2))
                >>> records.get("classification").size, records.get("classification").dtype
                (0, dtype('uint8'))

                ```
        """
        return self.column(name) if name in self else STANDARD.empty(name)

    @property
    def bounds(self) -> BBox:
        """The 2-D extent of the points, as a :class:`~pointclouds.geometry.BBox`.

        Raises:
            ValueError: when the table has no points, and so no extent.

        Examples:
            - The extent of three points:
                ```python
                >>> import numpy as np
                >>> records = PointRecords(np.array([1.0, 4.0, 2.0]), np.array([5.0, 9.0, 7.0]), np.zeros(3))
                >>> tuple(records.bounds)
                (1.0, 5.0, 4.0, 9.0)

                ```
        """
        if len(self) == 0:
            raise ValueError("a table with no points has no bounds")
        return BBox(float(self._x.min()), float(self._y.min()), float(self._x.max()), float(self._y.max()))

    # ------------------------------------------------------------------ new tables from this one

    def take(self, selector: Any) -> PointRecords:
        """Return the selected points, every column subset in step.

        Args:
            selector: a boolean mask of length `N`, an integer index array, or a slice - anything that indexes the
                point axis of a NumPy array.

        Returns:
            A new table holding only the selected points, with the same columns and CRS. Selecting nothing gives a
            table with zero rows and all of its columns.

        Examples:
            - An index array reorders as well as subsets:
                ```python
                >>> import numpy as np
                >>> records = PointRecords(np.arange(4.0), np.zeros(4), np.zeros(4), {"intensity": [10, 20, 30, 40]})
                >>> picked = records.take(np.array([3, 0]))
                >>> picked.x.tolist(), picked.column("intensity").tolist()
                ([3.0, 0.0], [40, 10])

                ```
        """
        attributes = {name: values[selector] for name, values in self._attributes.items()}
        return PointRecords._trusted(self._x[selector], self._y[selector], self._z[selector], attributes, self._crs)

    def select(self, names: Sequence[str]) -> PointRecords:
        """Return a table with only the named attribute columns.

        The coordinates are always kept: a table cannot do without them.

        Args:
            names: the attributes to keep, in any case. A name the table does not carry is ignored, and `x`, `y`
                and `z` may be listed or left out.

        Returns:
            A new table sharing this one's arrays, with the kept attributes in the order asked for.

        Examples:
            - Keep one attribute of two:
                ```python
                >>> import numpy as np
                >>> records = PointRecords(np.zeros(2), np.zeros(2), np.zeros(2), {"intensity": [1, 2], "red": [3, 4]})
                >>> records.select(["red", "nir"]).names
                ('x', 'y', 'z', 'red')

                ```
        """
        wanted = dict.fromkeys(name.lower() for name in names)
        attributes = {name: self._attributes[name] for name in wanted if name in self._attributes}
        return PointRecords._trusted(self._x, self._y, self._z, attributes, self._crs)

    def with_columns(self, **columns: Any) -> PointRecords:
        """Return a table with attribute columns added or replaced.

        Args:
            **columns: attribute name to array. Each must have one row per point; a standard dimension is cast to
                its canonical dtype.

        Returns:
            A new table sharing this one's other arrays. A name already held is replaced in place, keeping its
            position; a new name goes last.

        Raises:
            ValueError: when a name is `x`, `y` or `z` (use :meth:`with_coordinates`), or an array does not have
                one row per point.

        Examples:
            - Attach the result of a classification:
                ```python
                >>> import numpy as np
                >>> records = PointRecords(np.zeros(2), np.zeros(2), np.zeros(2))
                >>> labelled = records.with_columns(classification=[2, 1])
                >>> labelled.column("classification").tolist(), "classification" in records
                ([2, 1], False)

                ```
        """
        return self._with(columns, STANDARD.cast)

    def with_results(self, columns: Mapping[str, np.ndarray]) -> PointRecords:
        """Return a table with the columns an operation worked out, added or replaced.

        :meth:`with_columns` casts a standard dimension, which cuts off what the type does not hold. Here it keeps the
        type of the values then, as it does when it is read from a file.

        Args:
            columns: attribute name to array, each with one row per point.

        Returns:
            A new table sharing this one's other arrays.

        Raises:
            ValueError: when a name is `x`, `y` or `z`, or an array does not have one row per point.

        Examples:
            - The mean of two intensities, in a cloud that has them as a share:
                ```python
                >>> import numpy as np
                >>> records = PointRecords(np.zeros(1), np.zeros(1), np.zeros(1))
                >>> mean = {"intensity": np.array([0.25])}
                >>> records.with_results(mean).column("intensity"), records.with_columns(**mean).column("intensity")
                (array([0.25]), array([0], dtype=uint16))

                ```
        """
        return self._with(columns, STANDARD.fit)

    def _with(self, columns: Mapping[str, Any], convert: Callable[[str, Any], np.ndarray]) -> PointRecords:
        """Return a table with columns added or replaced, each converted from what was given.

        Args:
            columns: attribute name to what was given for it.
            convert: makes an array of it, told the name.

        Returns:
            A new table sharing this one's other arrays.

        Raises:
            ValueError: when a name is `x`, `y` or `z`, or an array does not have one row per point.
        """
        n = len(self)
        attributes = dict(self._attributes)
        for name, given in columns.items():
            key = name.lower()
            if key in _COORDINATES:
                raise ValueError(f"{name!r} is a coordinate, not an attribute; use with_coordinates to replace it")
            values = np.atleast_1d(convert(key, given))
            if len(values) != n:
                raise ValueError(f"{name} has length {len(values)}, expected {n}")
            attributes[key] = values
        return PointRecords._trusted(self._x, self._y, self._z, attributes, self._crs)

    def with_coordinates(self, x: Any, y: Any, z: Any, *, crs: CRS | str | int | None = _SAME) -> PointRecords:
        """Return a table with the same attributes at new coordinates.

        This is what a coordinate transform returns: the points are the same points, in the same order, so the
        attribute columns are carried over as they are.

        Args:
            x: `(N,)` new x-coordinates.
            y: `(N,)` new y-coordinates.
            z: `(N,)` new z-coordinates.
            crs: the CRS the new coordinates are in. Left out, the table keeps the one it has; `None` says that they
                are in no known CRS.

        Returns:
            A new table sharing this one's attribute arrays.

        Raises:
            ValueError: when the new coordinates do not have one value per point.

        Examples:
            - Shift a table east, keeping its CRS:
                ```python
                >>> import numpy as np
                >>> records = PointRecords(np.zeros(2), np.zeros(2), np.zeros(2), {"intensity": [5, 6]}, crs=28992)
                >>> moved = records.with_coordinates(records.x + 10, records.y, records.z)
                >>> moved.x.tolist(), moved.column("intensity").tolist(), moved.crs.to_epsg()
                ([10.0, 10.0], [5, 6], 28992)

                ```
        """
        x, y, z = (np.asarray(values, dtype=np.float64) for values in (x, y, z))
        n = len(self)
        if not (len(x) == len(y) == len(z) == n):
            raise ValueError(f"new coordinates must have {n} values each; got {len(x)}, {len(y)}, {len(z)}")
        return PointRecords._trusted(x, y, z, dict(self._attributes), self._crs if crs is _SAME else as_crs(crs))

    def copy(self) -> PointRecords:
        """Return a table that owns independent copies of every array.

        Returns:
            The copy, with the same columns and CRS. Its spatial index is built afresh when first asked for.

        Examples:
            - Editing the copy does not reach the original:
                ```python
                >>> import numpy as np
                >>> records = PointRecords(np.zeros(2), np.zeros(2), np.zeros(2), {"intensity": [5, 6]})
                >>> duplicate = records.copy()
                >>> duplicate.column("intensity")[0] = 99
                >>> records.column("intensity").tolist()
                [5, 6]

                ```
        """
        attributes = {name: values.copy() for name, values in self._attributes.items()}
        return PointRecords._trusted(self._x.copy(), self._y.copy(), self._z.copy(), attributes, self._crs)

    def detached_from(self, source: PointRecords) -> PointRecords:
        """Return a table that shares no array with another, copying only the arrays that are shared.

        Methods that change some columns hand the others on without copying them. A caller about to give the result
        to someone who may edit it in place uses this to keep such an edit from reaching back into `source`.

        Args:
            source: the table this one was made from.

        Returns:
            This table, with every array that uses the memory of one of `source`'s, as itself or as a view of it,
            replaced by a copy.

        Examples:
            - The coordinates were passed on, so they are copied; the new column was not, so it is not:
                ```python
                >>> import numpy as np
                >>> records = PointRecords(np.zeros(2), np.zeros(2), np.zeros(2))
                >>> labelled = records.with_columns(classification=[2, 5])
                >>> labelled.x is records.x
                True
                >>> own = labelled.detached_from(records)
                >>> own.x is records.x, own.column("classification") is labelled.column("classification")
                (False, True)

                ```
        """
        theirs = [source._x, source._y, source._z, *source._attributes.values()]

        def own(values: np.ndarray) -> np.ndarray:
            # Comparing the ends of the two memory ranges is quick. It can take interleaved columns for shared ones,
            # which costs a copy and no more.
            return values.copy() if any(np.may_share_memory(values, their) for their in theirs) else values

        attributes = {name: own(values) for name, values in self._attributes.items()}
        return PointRecords._trusted(own(self._x), own(self._y), own(self._z), attributes, self._crs)

    def chunks(self, size: int) -> Iterator[PointRecords]:
        """Iterate over the table in consecutive pieces of at most `size` points.

        Args:
            size: the number of points in each piece; the last holds whatever remains.

        Yields:
            The pieces, in order. Each shares this table's arrays (a slice is a view). A table with no points
            yields nothing.

        Raises:
            ValueError: when `size` is not positive.

        Examples:
            - Five points in pieces of two:
                ```python
                >>> import numpy as np
                >>> records = PointRecords(np.arange(5.0), np.zeros(5), np.zeros(5))
                >>> [len(piece) for piece in records.chunks(2)]
                [2, 2, 1]

                ```
        """
        if size <= 0:
            raise ValueError(f"size must be positive; got {size!r}")
        for start in range(0, len(self), size):
            yield self.take(slice(start, start + size))

    @classmethod
    def concatenate(cls, parts: Sequence[PointRecords]) -> PointRecords:
        """Join several tables into one, in order.

        A table with no points is a no-op participant: it contributes no rows and takes no part in resolving the
        CRS or in deciding which attributes are present, so it never turns a valid join into a conflict.

        Args:
            parts: the tables to join, in order.

        Returns:
            A new table holding every point of every part. Its attributes are those the point-carrying parts
            hold - standard dimensions first, in table order, then extras by name - and its CRS is the one they
            share. When no part carries points the result has none either, the columns of the first part, and the CRS
            of all parts, or none when they disagree.

        Raises:
            ValueError: when `parts` is empty, or the point-carrying parts disagree on CRS. A missing CRS counts
                as a CRS of its own, so joining a table that has one with a table that does not is a conflict.
            MissingDimensionError: when an attribute is present on some point-carrying parts but not on others.
                It is also a `ValueError`.

        Examples:
            - Two tables become one, in order:
                ```python
                >>> import numpy as np
                >>> a = PointRecords(np.zeros(2), np.zeros(2), np.zeros(2), {"intensity": [1, 2]})
                >>> b = PointRecords(np.ones(1), np.zeros(1), np.zeros(1), {"intensity": [3]})
                >>> joined = PointRecords.concatenate([a, b])
                >>> joined.x.tolist(), joined.column("intensity").tolist()
                ([0.0, 0.0, 1.0], [1, 2, 3])

                ```
            - An attribute must be on every part that has points, or on none:
                ```python
                >>> import numpy as np
                >>> a = PointRecords(np.zeros(1), np.zeros(1), np.zeros(1), {"intensity": [1]})
                >>> b = PointRecords(np.ones(1), np.zeros(1), np.zeros(1))
                >>> PointRecords.concatenate([a, b])
                Traceback (most recent call last):
                    ...
                pointclouds.errors.MissingDimensionError: cannot merge: 'intensity' is present on some clouds \
but not others; give every cloud the dimension, or none

                ```
        """
        parts = list(parts)
        if not parts:
            raise ValueError("merge needs at least one cloud")

        carrying = [part for part in parts if len(part)]
        if not carrying:
            first = parts[0]
            agreed = first._crs if all(same_crs(part._crs, first._crs) for part in parts) else None
            return cls._trusted(first._x, first._y, first._z, dict(first._attributes), agreed)
        crs = _shared_crs(carrying)

        carried = {name for part in carrying for name in part._attributes}
        attributes: dict[str, np.ndarray] = {}
        for name in STANDARD.order(carried):
            if not all(name in part._attributes for part in carrying):
                raise MissingDimensionError(
                    f"cannot merge: {name!r} is present on some clouds but not others; "
                    "give every cloud the dimension, or none"
                )
            attributes[name] = np.concatenate([part._attributes[name] for part in carrying])
        x, y, z = (np.concatenate([getattr(part, axis) for part in carrying]) for axis in ("_x", "_y", "_z"))
        return cls._trusted(x, y, z, attributes, crs)

    # ------------------------------------------------------------------ questions asked of the whole table

    def stack(self, names: Sequence[str] = ("x", "y", "z")) -> np.ndarray:
        """Stack columns side by side into an `(N, k)` float array.

        Args:
            names: the columns to stack, in any case.

        Returns:
            `(N, k)` float64 array, one column per name, in the order given.

        Raises:
            UnknownDimensionError: when a name is neither a column of this table nor a standard dimension.
            MissingDimensionError: when a name is a standard dimension this table does not carry.
            ValueError: when a named column is a vector `(N, k)` column, which has no single place in the stack.

        Examples:
            - Coordinates and an attribute together:
                ```python
                >>> import numpy as np
                >>> records = PointRecords(np.array([1.0, 2.0]), np.zeros(2), np.zeros(2), {"intensity": [7, 8]})
                >>> records.stack(("X", "intensity")).tolist()
                [[1.0, 7.0], [2.0, 8.0]]

                ```
        """
        lookup: dict[str, np.ndarray] = {"x": self._x, "y": self._y, "z": self._z, **self._attributes}
        # A known standard dimension the table does not carry resolves to an empty array (so it falls into the
        # "carries none of them" message below), rather than looking like a typo. A name that is neither held nor
        # a standard dimension is a genuine unknown.
        for name in names:
            key = name.lower()
            if key not in lookup and key in STANDARD:
                lookup[key] = STANDARD.empty(key)
        try:
            columns = [np.asarray(lookup[name.lower()], dtype=float) for name in names]
        except KeyError as exc:
            raise UnknownDimensionError(
                f"unknown dimension {exc.args[0]!r}; this cloud holds {sorted(lookup)}"
            ) from None
        width = len(self)
        absent = [name for name, column in zip(names, columns, strict=True) if column.size == 0 and width]
        vector = [name for name, column in zip(names, columns, strict=True) if column.ndim != 1]
        if absent:
            raise MissingDimensionError(
                f"cannot stack dimension(s) {absent} - this cloud carries none of them ({width} points, but "
                f"those arrays are empty); request only the dimensions it holds"
            )
        if vector:
            raise ValueError(
                f"cannot stack dimension(s) {vector} - they are not a single per-point scalar column "
                f"(a vector/multi-element extra); to_array stacks only 1-D (N,) dimensions"
            )
        return np.column_stack(columns) if columns else np.empty((width, 0), dtype=float)

    def with_crs(self, crs: CRS | str | int | None) -> PointRecords:
        """Return the same points, said to be in another CRS. Nothing is computed.

        Args:
            crs: the CRS the coordinates are in.

        Returns:
            A new table that shares its columns with this one.

        Examples:
            - For points from a source that names none:
                ```python
                >>> PointRecords([155000.0], [463000.0], [0.0]).with_crs(28992).crs.to_epsg()
                28992

                ```
        """
        return self.with_coordinates(self.x, self.y, self.z, crs=crs)

    def require_finite(self, axes: Sequence[str] = ("x", "y", "z")) -> None:
        """Refuse to go on when a point has no place.

        A reprojection with `on_invalid="mask"` leaves points whose coordinates are `NaN`. For work that looks at more
        than one point they are poison: the lowest corner of the cloud becomes `NaN`, and with it every cell and every
        distance counted from there.

        Args:
            axes: the coordinates that have to be finite.

        Raises:
            ValueError: when a point has one that is not, saying how many do and how to leave them out.

        Examples:
            - One of two points was masked:
                ```python
                >>> import numpy as np
                >>> PointRecords(np.array([1.0, np.nan]), np.zeros(2), np.zeros(2)).require_finite()
                Traceback (most recent call last):
                    ...
                ValueError: 1 of 2 points have no finite place; leave them out first, with \
cloud.select(np.isfinite(cloud.to_array()).all(axis=1))

                ```
        """
        placed = np.isfinite(self.stack(axes)).all(axis=1)
        if missing := len(self) - int(np.count_nonzero(placed)):
            raise ValueError(
                f"{missing} of {len(self)} points have no finite place; leave them out first, with "
                "cloud.select(np.isfinite(cloud.to_array()).all(axis=1))"
            )

    def lowest_at_each_place(self) -> np.ndarray:
        """Find the lowest point at every x/y, for a surface that can have one height per place.

        Returns:
            The indices of those points, sorted by x and then y, so they do not depend on the order of the table.

        Examples:
            - Two returns from one place, and a point elsewhere:
                ```python
                >>> import numpy as np
                >>> records = PointRecords(np.array([5.0, 0.0, 5.0]), np.zeros(3), np.array([9.0, 1.0, 2.0]))
                >>> records.lowest_at_each_place().tolist()
                [1, 2]

                ```
        """
        order = np.lexsort((self._z, self._y, self._x))
        x, y = self._x[order], self._y[order]
        # Sorted by height last, the first point at each place is its lowest.
        return order[np.append(True, (np.diff(x) != 0) | (np.diff(y) != 0))[: len(order)]]

    def index(self, dims: int = 2) -> SpatialIndex:
        """Return a spatial index over the points, built on first use and kept.

        An edit made to the coordinate arrays in place is noticed the next time the index is asked for, which then
        builds it again. An index already handed out keeps answering for the coordinates it was built from.

        Args:
            dims: `2` to index `(x, y)`, the neighbourhoods gridding uses, or `3` to index `(x, y, z)`.

        Returns:
            The :class:`~pointclouds.index.SpatialIndex`. While the coordinates stay as they are, asking again for
            the same `dims` returns the same object, so several operations on one table share one tree.

        Raises:
            ValueError: when `dims` is neither `2` nor `3`, or a point has a coordinate that is not finite.

        Examples:
            - The index is built once:
                ```python
                >>> import numpy as np
                >>> records = PointRecords(np.arange(4.0), np.zeros(4), np.zeros(4))
                >>> records.index() is records.index()
                True
                >>> records.index(3).dims
                3

                ```
        """
        if dims not in (2, 3):
            raise ValueError(f"dims must be 2 or 3; got {dims!r}")
        self.require_finite(_COORDINATES[:dims])
        axes = np.column_stack((self._x, self._y) if dims == 2 else (self._x, self._y, self._z))
        held = self._index.get(dims)
        # Comparing the coordinates is a single pass over them; building the tree is far more. Without the check, a
        # caller who shifts `x` in place would silently get neighbours from where the points used to be.
        if held is None or not np.array_equal(held.coordinates, axes):
            held = self._index[dims] = SpatialIndex(axes)
        return held

    # ------------------------------------------------------------------ in and out of other shapes

    @classmethod
    def from_laspy(
        cls,
        source: Any,
        names: Sequence[str] | None = None,
        *,
        extras: bool = False,
        crs: CRS | str | int | None = None,
    ) -> PointRecords:
        """Build a table from a laspy record source.

        Both `laspy.LasData` (a whole-file read) and `laspy.ScaleAwarePointRecord` (a chunk or a COPC query
        result) work: each has a `point_format` that lists its dimensions, and attribute access per dimension.

        Args:
            source: the laspy object to read.
            names: the standard dimensions to take, as canonical lower-case names; `None` takes every standard
                dimension. The coordinates are always read, whatever is asked for. A dimension the source's point
                format does not declare is simply not in the result.
            extras: when `True`, every extra (`ExtraBytes`) dimension the source carries is taken too, in its own
                dtype and under its lower-cased name: a file's `HeightAboveGround` becomes `heightaboveground`. An
                extra whose name collides with a standard dimension is left out: that dimension is read through the
                standard path, so a custom dimension can never overwrite it.
            crs: the CRS of the source, usually parsed from its header.

        Returns:
            The table. Every array is an owning copy, never a view into the source's packed record buffer - a
            view would keep the whole buffer alive behind a single column and let a caller edit the source
            through it.

        Examples:
            - Only what the point format declares is read, each cast to its canonical dtype:
                ```python
                >>> import laspy
                >>> import numpy as np
                >>> las = laspy.LasData(laspy.LasHeader(version="1.4", point_format=6))
                >>> las.x, las.y, las.z = np.array([1.0]), np.array([2.0]), np.array([3.0])
                >>> las.classification = np.array([5])
                >>> records = PointRecords.from_laspy(las, ("classification", "red"))
                >>> records.names, records.column("classification").dtype
                (('x', 'y', 'z', 'classification'), dtype('uint8'))

                ```
            - An extra dimension is found whatever its case, and keeps its dtype:
                ```python
                >>> import laspy
                >>> import numpy as np
                >>> header = laspy.LasHeader(version="1.4", point_format=6)
                >>> header.add_extra_dim(laspy.ExtraBytesParams(name="Amplitude", type="f4"))
                >>> las = laspy.LasData(header)
                >>> las.x, las["Amplitude"] = np.zeros(2), np.array([1.5, 2.5])
                >>> PointRecords.from_laspy(las, (), extras=True).column("amplitude").tolist()
                [1.5, 2.5]

                ```
        """
        # laspy matches names case-sensitively, so each lookup uses the spelling the file stores and only the key is
        # lower-cased. The first spelling wins: the point format lists its standard fields before any extra, so an
        # extra called `Red` feeds the red channel only when the format has none of its own.
        stored: dict[str, str] = {}
        for spelling in map(str, source.point_format.dimension_names):
            stored.setdefault(spelling.lower(), spelling)
        requested = STANDARD.names if names is None else tuple(names)
        x, y, z = (np.array(getattr(source, axis), dtype=np.float64, copy=True) for axis in _COORDINATES)
        attributes = {
            name: np.array(getattr(source, stored[name]), dtype=STANDARD[name].dtype, copy=True)
            for name in requested
            if name not in _COORDINATES and name in stored
        }
        if extras:
            attributes.update(_extra_columns(source))
        return cls._trusted(x, y, z, attributes, as_crs(crs))

    @classmethod
    def from_mapping(
        cls, arrays: Mapping[str, Any], *, crs: CRS | str | int | None = None, cast: bool = True
    ) -> PointRecords:
        """Build a table from one mapping that holds the coordinates and the attributes together.

        This is the shape the readers hand records over in: `{"x": ..., "y": ..., "z": ..., "intensity": ...}`.

        Args:
            arrays: a mapping with `x`, `y` and `z`, plus any attributes. The rules of the constructor apply.
            crs: the CRS the coordinates are in.
            cast: whether standard dimensions are cast to their dtype; see the constructor.

        Returns:
            The table.

        Raises:
            KeyError: when `arrays` lacks `x`, `y` or `z`.
            ValueError: when the arrays do not line up (see the constructor).

        Examples:
            - One mapping in, one table out:
                ```python
                >>> import numpy as np
                >>> arrays = {"x": np.zeros(2), "y": np.zeros(2), "z": np.zeros(2), "intensity": np.array([1, 2])}
                >>> PointRecords.from_mapping(arrays).names
                ('x', 'y', 'z', 'intensity')

                ```
        """
        attributes = {name: values for name, values in arrays.items() if name not in _COORDINATES}
        return cls(arrays["x"], arrays["y"], arrays["z"], attributes, crs=crs, cast=cast)

    def to_structured(self) -> np.ndarray:
        """Return the table as one NumPy structured array, a field per column.

        A structured array is the common currency of point-cloud tools: PDAL's Python bindings exchange them, and
        a data frame can be built from one directly. The CRS is not part of the array.

        Returns:
            An `(N,)` structured array with fields `x`, `y`, `z` and one per attribute, each of the column's own
            dtype. A vector `(N, k)` column becomes a `k`-element sub-array field. The data is a copy.

        Examples:
            - One field per column:
                ```python
                >>> import numpy as np
                >>> records = PointRecords(np.zeros(2), np.zeros(2), np.zeros(2), {"intensity": [7, 8]})
                >>> array = records.to_structured()
                >>> array.dtype.names, array["intensity"].tolist()
                (('x', 'y', 'z', 'intensity'), [7, 8])

                ```
        """
        columns = {name: self.column(name) for name in self.names}
        dtype = np.dtype([(name, values.dtype, values.shape[1:]) for name, values in columns.items()])
        array = np.empty(len(self), dtype=dtype)
        for name, values in columns.items():
            array[name] = values
        return array

    @classmethod
    def from_structured(cls, array: np.ndarray, *, crs: CRS | str | int | None = None) -> PointRecords:
        """Build a table from a NumPy structured array, one column per field.

        Field names are matched to the standard dimensions ignoring case and underscores, so the PascalCase names
        PDAL uses (`X`, `Intensity`, `ReturnNumber`, `GpsTime`) work as they are. The exception is `scan_angle`,
        which only matches that exact name: PDAL's scan angle is in degrees and this package's is the LAS 1.4
        field in 0.006-degree steps, so the two must not be mixed up. Any other field is kept as an extra
        dimension under its lower-cased name.

        A standard dimension gets the type it always has when that holds every value, and keeps its own otherwise: an
        intensity of fractions, as PCL stores it, stays what it is.

        Args:
            array: an `(N,)` structured array with fields for `x`, `y` and `z`, holding real (already scaled)
                coordinates.
            crs: the CRS the coordinates are in, since the array cannot carry one.

        Returns:
            The table.

        Raises:
            ValueError: when `array` is not a one-dimensional structured array, lacks a coordinate field, or has
                two fields that name the same dimension.

        Examples:
            - PDAL's spelling is understood:
                ```python
                >>> import numpy as np
                >>> array = np.zeros(2, dtype=[("X", "f8"), ("Y", "f8"), ("Z", "f8"), ("ReturnNumber", "u1")])
                >>> PointRecords.from_structured(array).names
                ('x', 'y', 'z', 'return_number')

                ```
        """
        array = np.asarray(array)
        if array.dtype.names is None or array.ndim != 1:
            raise ValueError(f"expected an (N,) structured array; got shape {array.shape} of dtype {array.dtype}")
        columns: dict[str, np.ndarray] = {}
        for field in array.dtype.names:
            canonical = STANDARD.from_external(field)
            name = field.lower() if canonical in (None, "scan_angle") else canonical
            if name in columns:
                raise ValueError(f"two fields name the dimension {name!r}; the array has {list(array.dtype.names)}")
            columns[name] = STANDARD.fit(name, np.array(array[field], copy=True))
        missing = [axis for axis in _COORDINATES if axis not in columns]
        if missing:
            raise ValueError(f"the array has no field for {missing}; it has {list(array.dtype.names)}")
        return cls.from_mapping(columns, crs=crs, cast=False)

    def to_columns(self) -> dict[str, np.ndarray]:
        """Return the table as plain columns of one number per point, for a format that knows nothing else.

        A dimension with several values per point has a column for each, labelled `rotation[0]`, `rotation[1]` and so
        on.

        Returns:
            Label to `(N,)` array, in table order. The arrays are views of the table's own.

        Examples:
            - A colour is three columns:
                ```python
                >>> records = PointRecords([1.0], [2.0], [3.0], {"color": [[0.5, 0.0, 1.0]]})
                >>> list(records.to_columns())
                ['x', 'y', 'z', 'color[0]', 'color[1]', 'color[2]']

                ```
        """
        columns = {}
        for name in self.names:
            values = self.column(name)
            for place in np.ndindex(values.shape[1:]):
                columns[f"{name}[{','.join(map(str, place))}]" if place else name] = values[:, *place]
        return columns

    @classmethod
    def from_columns(
        cls, columns: Iterable[tuple[str, np.ndarray]], *, crs: CRS | str | int | None = None
    ) -> PointRecords:
        """Build a table from plain columns, the inverse of :meth:`to_columns`.

        Args:
            columns: the label and the `(N,)` values of each. The labels are understood as :meth:`from_structured` does,
                and those of the form `name[0]`, `name[1]` are one dimension.
            crs: the CRS the coordinates are in.

        Returns:
            The table.

        Raises:
            ValueError: when a coordinate is missing, a dimension is named twice or only some of its values are there,
                or a column holds something other than numbers.

        Examples:
            - The values of a dimension can be given in any order:
                ```python
                >>> zero = np.zeros(1)
                >>> given = [("X", zero), ("Y", zero), ("Z", zero), ("speed[1]", zero + 5), ("speed[0]", zero + 4)]
                >>> PointRecords.from_columns(given).column("speed").tolist()
                [[4.0, 5.0]]

                ```
        """
        parts: dict[str, dict[tuple[int, ...], np.ndarray]] = {}
        for label, values in columns:
            part = _PART.fullmatch(label)
            if values.dtype.kind not in "biuf":
                raise ValueError(f"column {label!r} holds {values.dtype}, and a point has numbers only")
            name, place = (part[1], tuple(map(int, part[2].split(",")))) if part else (label, ())
            if place in parts.setdefault(name, {}):
                raise ValueError(f"two columns are labelled {label!r}")
            parts[name][place] = values
        fields, whole = [], []
        for name, places in parts.items():
            shape = tuple(max(axis) + 1 for axis in zip(*places, strict=False))
            if set(places) != set(np.ndindex(shape)):
                raise ValueError(f"{name!r} has columns for {sorted(places)} only, which is not all of its values")
            values = np.stack([places[place] for place in np.ndindex(shape)], axis=1)
            whole.append(values.reshape(len(values), *shape))
            fields.append((name, values.dtype, shape))
        array = np.empty(len(whole[0]) if whole else 0, dtype=fields)
        for (name, *_), values in zip(fields, whole, strict=True):
            array[name] = values
        return cls.from_structured(array, crs=crs)

    def to_pandas(self) -> pd.DataFrame:
        """Return the table as a pandas data frame, with the columns of :meth:`to_columns`.

        Returns:
            The frame. It is a copy, with rows numbered from zero, and has the CRS as WKT under `crs` in its `attrs`,
            which most pandas operations keep.

        Raises:
            MissingExtraError: when pandas is not installed. It is also an `ImportError`.

        Examples:
            - A colour is three columns:
                ```python
                >>> records = PointRecords([1.0], [2.0], [3.0], {"color": [[0.5, 0.0, 1.0]]})
                >>> records.to_pandas().columns.tolist()  # doctest: +SKIP
                ['x', 'y', 'z', 'color[0]', 'color[1]', 'color[2]']

                ```
        """
        frame = _require_pandas().DataFrame(self.to_columns(), copy=True)
        if self.crs is not None:
            frame.attrs["crs"] = self.crs.to_wkt()
        return frame

    @classmethod
    def from_pandas(cls, frame: pd.DataFrame, *, crs: CRS | str | int | None = None) -> PointRecords:
        """Build a table from a pandas data frame, one dimension per column.

        Args:
            frame: a frame of numbers with columns for `x`, `y` and `z`. The labels are understood as
                :meth:`from_columns` does. The index is left out.
            crs: the CRS the coordinates are in; `None` takes the one :meth:`to_pandas` left in `frame.attrs`, if any.

        Returns:
            The table.

        Raises:
            ValueError: when the frame does not describe points; see :meth:`from_columns`.

        Examples:
            - There and back again:
                ```python
                >>> records = PointRecords([1.0], [2.0], [3.0], {"color": [[0.5, 0.0, 1.0]]}, crs="EPSG:28992")
                >>> back = PointRecords.from_pandas(records.to_pandas())  # doctest: +SKIP
                >>> back.names, back.column("color").tolist(), back.crs.to_epsg()  # doctest: +SKIP
                (('x', 'y', 'z', 'color'), [[0.5, 0.0, 1.0]], 28992)

                ```
        """
        columns = ((str(label), series.to_numpy()) for label, series in frame.items())
        return cls.from_columns(columns, crs=frame.attrs.get("crs") if crs is None else crs)

    def as_dict(self, names: Sequence[str] | None = None) -> dict[str, np.ndarray]:
        """Return the columns as a plain mapping with no missing key.

        This is the readers' long-standing record contract: every requested dimension is a key, and a dimension
        the table does not carry is a zero-length array of the right dtype, never a missing key - so a caller can
        index the result by any name it asked for.

        Args:
            names: the dimensions to return, as canonical lower-case names, in the order wanted. `None` returns
                `x`, `y`, `z`, every standard dimension, and then every extra the table carries.

        Returns:
            A new dict of name to array. The arrays are the table's own.

        Examples:
            - An absent dimension is an empty array, not a missing key:
                ```python
                >>> import numpy as np
                >>> records = PointRecords(np.zeros(2), np.zeros(2), np.zeros(2), {"intensity": [1, 2]})
                >>> arrays = records.as_dict(("intensity", "nir"))
                >>> list(arrays), arrays["nir"].size, arrays["nir"].dtype
                (['intensity', 'nir'], 0, dtype('uint16'))

                ```
        """
        if names is None:
            extra = [name for name in self._attributes if name not in STANDARD]
            names = (*STANDARD.names, *extra)
        return {name: self.get(name) for name in names}


def _require_pandas() -> Any:
    """Import pandas, or raise a hint that names the extra.

    Returns:
        The module.

    Raises:
        MissingExtraError: when it is not installed.
    """
    try:
        import pandas
    except ModuleNotFoundError as exc:
        raise MissingExtraError(
            "exchanging points with a data frame needs pandas. Install it with: pip install pointclouds[pandas]"
        ) from exc
    return pandas


def _extra_columns(source: Any) -> dict[str, np.ndarray]:
    """Read the extra (`ExtraBytes`) dimensions a laspy source carries, in file order.

    Args:
        source: a laspy record source (`LasData` or `ScaleAwarePointRecord`).

    Returns:
        Lower-cased name to an owning copy of the column, in its own dtype. A dimension whose lower-cased name is a
        standard one is left out, since it is read through the standard path.
    """
    spellings = map(str, getattr(source.point_format, "extra_dimension_names", None) or ())
    return {
        name.lower(): np.array(getattr(source, name), copy=True) for name in spellings if name.lower() not in STANDARD
    }


def _shared_crs(parts: Sequence[PointRecords]) -> CRS | None:
    """Return the one CRS the tables share, or raise when they disagree.

    `None` (no known SRS) is treated as a distinct value, so joining a table that has a CRS with one that does not
    is a conflict rather than a silent guess.

    Args:
        parts: the tables whose CRSs must agree, at least one.

    Returns:
        The shared CRS, or `None`.

    Raises:
        ValueError: when the tables hold more than one distinct CRS.
    """
    distinct: list[CRS | None] = []
    for crs in (part.crs for part in parts):
        if not any(same_crs(crs, seen) for seen in distinct):
            distinct.append(crs)
    if len(distinct) > 1:
        shown = ", ".join("None" if crs is None else crs.to_string() for crs in distinct)
        raise ValueError(f"cannot merge clouds with conflicting CRSs: {{{shown}}}")
    return distinct[0]
