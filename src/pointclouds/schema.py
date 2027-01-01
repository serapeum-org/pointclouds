"""The dimension vocabulary: which per-point dimensions exist, what each is called and how it is stored.

A point cloud is a table of parallel arrays, one per *dimension* - the coordinates `x` / `y` / `z` and any number
of attributes (`intensity`, `classification`, `gps_time`, ...). Every layer of the package needs to agree on the
same handful of questions about a dimension: what is its canonical name, what dtype does it hold, is it one of
the standard ones, in what order are dimensions listed. This module is the one place that answers them, so the
readers, the operations and the container cannot drift apart.

- :class:`Dimension` describes one dimension: its name, dtype and width.
- :class:`Schema` is an ordered collection of dimensions with the lookups the package needs.
- :data:`STANDARD` is the schema of the LAS standard dimensions this package maps.
- :data:`SPLAT` is the schema of the per-point Gaussian-splat attributes.

It sits at the bottom of the package: it imports only `numpy` and :mod:`pointclouds.errors`, so every other
module may import it.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import DTypeLike

from pointclouds.errors import UnknownDimensionError

__all__ = ["SPLAT", "STANDARD", "Dimension", "Schema"]

#: Dimensions another library calls by a different word, not just a different spelling: its name, lower-cased and
#: without underscores, to this package's. PDAL's near-infrared dimension is `Infrared`, also `NearInfrared`.
_SYNONYMS = {"infrared": "nir", "nearinfrared": "nir"}


@dataclass(frozen=True, init=False)
class Dimension:
    """One per-point dimension: its name, the dtype it is stored as, and how many values each point has.

    Attributes:
        name: the canonical name, lower-case with underscores (`return_number`, not `ReturnNumber`).
        dtype: the :class:`numpy.dtype` the dimension's array is cast to.
        width: how many values each point carries. `1` for an ordinary `(N,)` dimension; `k` for a vector
            dimension stored as an `(N, k)` array, such as a 4-element rotation quaternion.
        averages: whether the mean of several values is a value of the same kind. That of quaternions is not a rotation.

    Examples:
        - Anything :class:`numpy.dtype` accepts is normalised to a dtype:
            ```python
            >>> import numpy as np
            >>> Dimension("intensity", np.uint16).dtype
            dtype('uint16')
            >>> Dimension("gps_time", "f8").dtype == np.dtype(np.float64)
            True

            ```
        - A vector dimension states its width:
            ```python
            >>> Dimension("rotation", np.float32, width=4).width
            4

            ```
        - A name that is not lower-case is refused, so two spellings can never name one dimension:
            ```python
            >>> Dimension("Intensity", np.uint16)
            Traceback (most recent call last):
                ...
            ValueError: a dimension name must be lower-case; got 'Intensity'

            ```
    """

    name: str
    dtype: np.dtype
    width: int
    averages: bool

    def __init__(self, name: str, dtype: DTypeLike, width: int = 1, *, averages: bool = True) -> None:
        """Describe a dimension, normalising the dtype.

        Args:
            name: the canonical name; must be lower-case.
            dtype: anything :class:`numpy.dtype` accepts - a NumPy type, a string code or a dtype.
            width: how many values each point carries; `1` unless the dimension is a vector.
            averages: whether the mean of several values is a value of the same kind.

        Raises:
            ValueError: when `name` is empty or not lower-case, or `width` is below `1`.
        """
        if not name or name != name.lower():
            raise ValueError(f"a dimension name must be lower-case; got {name!r}")
        if width < 1:
            raise ValueError(f"a dimension's width must be at least 1; got {width!r}")
        # The class is frozen, so the fields are set through object.__setattr__ - once, here.
        object.__setattr__(self, "name", name)
        object.__setattr__(self, "dtype", np.dtype(dtype))
        object.__setattr__(self, "width", width)
        object.__setattr__(self, "averages", averages)


class Schema:
    """An ordered collection of dimensions, looked up by canonical name.

    Lookups are case-insensitive: `"X"`, `"x"` and `"Intensity"` find the dimensions `x` and `intensity`. The
    order of the dimensions is the order they were given in, which is the order the package lists them in
    everywhere.

    Examples:
        - Build a schema and look dimensions up in any case:
            ```python
            >>> import numpy as np
            >>> schema = Schema([Dimension("x", np.float64), Dimension("intensity", np.uint16)])
            >>> "Intensity" in schema, "red" in schema
            (True, False)
            >>> schema["INTENSITY"].dtype
            dtype('uint16')
            >>> list(schema)
            ['x', 'intensity']

            ```
        - An array is cast to its dimension's dtype; a name the schema does not hold passes through unchanged:
            ```python
            >>> import numpy as np
            >>> schema = Schema([Dimension("intensity", np.uint16)])
            >>> schema.cast("intensity", [1, 2]).dtype
            dtype('uint16')
            >>> schema.cast("amplitude", np.array([1.5], dtype=np.float32)).dtype
            dtype('float32')

            ```
    """

    def __init__(self, dimensions: Iterable[Dimension] = ()) -> None:
        """Build a schema from dimensions, in the order given.

        Args:
            dimensions: the dimensions to hold. A later one may not reuse an earlier one's name.

        Raises:
            ValueError: when two dimensions share a name.
        """
        self._dimensions: dict[str, Dimension] = {}
        for dimension in dimensions:
            self.register(dimension)

    def __contains__(self, name: object) -> bool:
        """Whether the schema holds a dimension called `name`, in any case."""
        return isinstance(name, str) and name.lower() in self._dimensions

    def __getitem__(self, name: str) -> Dimension:
        """Return the dimension called `name`, in any case.

        Raises:
            UnknownDimensionError: when the schema holds no such dimension.
        """
        try:
            return self._dimensions[name.lower()]
        except KeyError:
            raise UnknownDimensionError(f"unknown dimension {name!r}; this schema holds {list(self)}") from None

    def __iter__(self) -> Iterator[str]:
        """Iterate over the canonical names, in schema order."""
        return iter(self._dimensions)

    def __len__(self) -> int:
        """How many dimensions the schema holds."""
        return len(self._dimensions)

    def __repr__(self) -> str:
        """Show the names the schema holds."""
        return f"Schema({list(self)})"

    @property
    def names(self) -> tuple[str, ...]:
        """The canonical names, in schema order.

        Examples:
            - The standard schema starts with the coordinates:
                ```python
                >>> STANDARD.names[:4]
                ('x', 'y', 'z', 'intensity')

                ```
        """
        return tuple(self._dimensions)

    def register(self, dimension: Dimension) -> None:
        """Add a dimension to the schema, after the ones it already holds.

        This is what keeps the vocabulary open: a schema can be extended with a dimension the package derives
        (a height above ground, a cluster id) so that it is cast, ordered and listed like the built-in ones.

        Args:
            dimension: the dimension to add.

        Raises:
            ValueError: when the schema already holds a dimension of that name with a different dtype or width.
                Registering an identical dimension again is a no-op.

        Examples:
            - A registered dimension is found and cast like any other:
                ```python
                >>> import numpy as np
                >>> schema = Schema([Dimension("x", np.float64)])
                >>> schema.register(Dimension("height_above_ground", np.float32))
                >>> schema.cast("height_above_ground", [1, 2]).dtype
                dtype('float32')

                ```
            - Redefining a name with a different dtype is refused:
                ```python
                >>> import numpy as np
                >>> schema = Schema([Dimension("x", np.float64)])
                >>> schema.register(Dimension("x", np.float32))
                Traceback (most recent call last):
                    ...
                ValueError: dimension 'x' is already registered as float64 (width 1); cannot redefine it as \
float32 (width 1)

                ```
        """
        existing = self._dimensions.get(dimension.name)
        if existing is not None and existing != dimension:
            raise ValueError(
                f"dimension {dimension.name!r} is already registered as {existing.dtype} (width {existing.width}); "
                f"cannot redefine it as {dimension.dtype} (width {dimension.width})"
            )
        self._dimensions[dimension.name] = dimension

    def resolve(self, names: Sequence[str] | None) -> tuple[str, ...]:
        """Normalise a caller's dimension list to canonical names this schema holds.

        Args:
            names: dimension names in any case, or `None` for every dimension of the schema.

        Returns:
            The requested names, lower-cased and de-duplicated, in the order first given.

        Raises:
            UnknownDimensionError: when a requested name is not in the schema, listing what is. It is also a
                `KeyError`.

        Examples:
            - Names are normalised and the caller's order is kept:
                ```python
                >>> STANDARD.resolve(("Z", "Intensity", "z"))
                ('z', 'intensity')

                ```
            - `None` asks for everything:
                ```python
                >>> STANDARD.resolve(None) == STANDARD.names
                True

                ```
        """
        if names is None:
            return self.names
        # Lower-case and de-duplicate, preserving first-seen order, so ("Z", "z") - or a forced x/y/z that
        # overlaps the request - does not carry a repeated name into the result.
        requested = tuple(dict.fromkeys(name.lower() for name in names))
        unknown = [name for name in requested if name not in self._dimensions]
        if unknown:
            raise UnknownDimensionError(
                f"unknown standard dimension(s) {unknown}; this engine reads {sorted(self._dimensions)}"
            )
        return requested

    def cast(self, name: str, values: object) -> np.ndarray:
        """Return `values` as an array of the dimension's dtype.

        Args:
            name: the dimension name, in any case.
            values: anything :func:`numpy.asarray` accepts.

        Returns:
            The array, cast to the dimension's dtype when the schema holds `name`. A name the schema does not
            hold - an extra, per-file dimension - is converted to an array and keeps its own dtype.

        Examples:
            - A standard dimension is cast, an extra is left alone:
                ```python
                >>> import numpy as np
                >>> STANDARD.cast("classification", [2, 5]).dtype
                dtype('uint8')
                >>> STANDARD.cast("amplitude", np.array([1.5], "f4")).dtype
                dtype('float32')

                ```
        """
        dimension = self._dimensions.get(name.lower())
        return np.asarray(values) if dimension is None else np.asarray(values, dtype=dimension.dtype)

    def fit(self, name: str, values: object) -> np.ndarray:
        """Return `values` in the dimension's dtype when that holds every one of them, and as they are otherwise.

        For data from outside, whose type nobody here chose: :meth:`cast` would cut fractions off and wrap what is out
        of range.

        Args:
            name: the dimension name, in any case.
            values: anything :func:`numpy.asarray` accepts.

        Returns:
            The array, in one dtype or the other. A name the schema does not hold keeps its own.

        Examples:
            - An intensity LAS could hold, and one that some other program stores as a share:
                ```python
                >>> import numpy as np
                >>> STANDARD.fit("intensity", np.array([0.0, 180.0])).dtype
                dtype('uint16')
                >>> STANDARD.fit("intensity", np.array([0.0, 0.18])).tolist()
                [0.0, 0.18]

                ```
        """
        dimension = self._dimensions.get(name.lower())
        values = np.asarray(values)
        if dimension is None or dimension.dtype.kind == "f" or values.dtype.kind not in "biuf" or not values.size:
            return self.cast(name, values)
        if values.dtype.kind == "f" and not np.array_equal(values, np.trunc(values)):
            return values
        limits = np.iinfo(dimension.dtype)
        fits = limits.min <= values.min() and values.max() <= limits.max
        return self.cast(name, values) if fits else values

    def empty(self, name: str) -> np.ndarray:
        """Return a zero-length array standing for a dimension that is not there.

        Args:
            name: the dimension name, in any case.

        Returns:
            A `(0,)` array of the dimension's dtype, or of `float64` for a name the schema does not hold.

        Examples:
            - The placeholder has the dtype the real array would have:
                ```python
                >>> STANDARD.empty("classification").dtype, STANDARD.empty("classification").shape
                (dtype('uint8'), (0,))
                >>> STANDARD.empty("amplitude").dtype
                dtype('float64')

                ```
        """
        dimension = self._dimensions.get(name.lower())
        return np.empty(0, dtype=np.float64 if dimension is None else dimension.dtype)

    def order(self, names: Iterable[str]) -> list[str]:
        """Sort names the way the package lists dimensions: schema dimensions first, then the rest by name.

        Args:
            names: canonical (lower-case) names, in any order; duplicates are dropped.

        Returns:
            The names this schema holds, in schema order, followed by the others sorted alphabetically.

        Examples:
            - Standard dimensions keep their table order and extras follow:
                ```python
                >>> STANDARD.order({"amplitude", "red", "classification", "aaa"})
                ['classification', 'red', 'aaa', 'amplitude']

                ```
        """
        given = set(names)
        return [name for name in self._dimensions if name in given] + sorted(given - self._dimensions.keys())

    def from_external(self, name: str) -> str | None:
        """Map a dimension name spelt another library's way onto this schema's canonical name.

        Other tools spell dimensions without underscores and in mixed case - `ReturnNumber`, `GpsTime`,
        `PointSourceId`. The match ignores case and underscores, so each of those finds `return_number`,
        `gps_time` and `point_source_id`. PDAL's `Infrared` (or `NearInfrared`) finds `nir`.

        Args:
            name: a dimension name in any spelling.

        Returns:
            The canonical name, or `None` when the schema holds no dimension that matches.

        Examples:
            - PascalCase and snake_case find the same dimension:
                ```python
                >>> STANDARD.from_external("ReturnNumber"), STANDARD.from_external("return_number")
                ('return_number', 'return_number')

                ```
            - A name with no counterpart is not guessed at:
                ```python
                >>> STANDARD.from_external("ScanAngleRank") is None
                True

                ```
        """
        key = name.lower().replace("_", "")
        key = _SYNONYMS.get(key, key)
        for canonical in self._dimensions:
            if canonical.replace("_", "") == key:
                return canonical
        return None


#: The LAS standard dimensions this package maps onto :class:`~pointclouds.points.PointCloud`, with the dtype each
#: array is cast to. A given file's point format carries only some of them.
#:
#: `scan_angle` is the LAS 1.4 field (point formats 6-10), an int16 in 0.006-degree increments. The legacy
#: `scan_angle_rank` of point formats 0-5 (int8, whole degrees) has different units and is deliberately not a
#: dimension here, so a cross-format read or write never silently rescales the angle.
STANDARD = Schema(
    [
        Dimension("x", np.float64),
        Dimension("y", np.float64),
        Dimension("z", np.float64),
        Dimension("intensity", np.uint16),
        Dimension("return_number", np.uint8),
        Dimension("number_of_returns", np.uint8),
        Dimension("classification", np.uint8),
        Dimension("scan_angle", np.int16),
        Dimension("user_data", np.uint8),
        Dimension("point_source_id", np.uint16),
        Dimension("gps_time", np.float64),
        Dimension("red", np.uint16),
        Dimension("green", np.uint16),
        Dimension("blue", np.uint16),
        Dimension("nir", np.uint16),
    ]
)

#: The per-point Gaussian-splat attributes, as the splat readers return them: a linear per-axis `scale`, a
#: w-first `rotation` quaternion, an `opacity` in 0-1 and an RGB `color` in nominally 0-1.
SPLAT = Schema(
    [
        Dimension("scale", np.float32, width=3),
        Dimension("rotation", np.float32, width=4, averages=False),
        Dimension("opacity", np.float32),
        Dimension("color", np.float32, width=3),
    ]
)
