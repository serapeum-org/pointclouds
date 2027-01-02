"""How the points of a grid cell become one number.

An :class:`Aggregator` fills a grid. There are two kinds, and they are different operations:

- A :class:`Reducer` turns the values a window gives a cell into one: a minimum, a mean, a percentile. A cell no point
  reaches stays empty. The names follow PDAL's `writers.gdal` vocabulary.
- An :class:`Interpolator` fits a surface to every point and reads it at each cell centre, so it fills cells no point
  lands in. It has no use for a window.

:meth:`Aggregator.parse` turns a name such as `"p95"` into the object. A new aggregate is one subclass, named on its
class line; it is then accepted by name wherever an aggregate is, and as an object without a name.

```python
@dataclass(frozen=True)
class Spread(Reducer, name="spread"):
    def reduce(self, contributions, ngroups, nodata=np.nan):
        spread = Max().reduce(contributions, ngroups) - Min().reduce(contributions, ngroups)
        return np.where(np.isnan(spread), nodata, spread)
```
"""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, fields
from typing import Any, ClassVar

import numpy as np

from pointclouds._registry import Registry
from pointclouds.geometry import GridGeometry
from pointclouds.index import SpatialIndex
from pointclouds.ops.windows import CellWindow, Contributions
from pointclouds.records import PointRecords

__all__ = [
    "Aggregator",
    "Count",
    "Idw",
    "Interpolator",
    "Max",
    "Mean",
    "MergeableReducer",
    "Min",
    "Nearest",
    "Percentile",
    "Rbf",
    "Reducer",
    "Stdev",
    "Tin",
]

#: Matches a percentile aggregate such as `p95` or `p99.5` and captures the percentile.
_PERCENTILE = re.compile(r"^p(\d{1,3}(?:\.\d+)?)$")

#: Floor on the distance used for weighting, so a point sitting on a cell centre does not divide by zero.
_NEAREST_DISTANCE = 1e-12

#: The state a mergeable reducer carries from one chunk to the next: one or more arrays with a value per group.
State = tuple[np.ndarray, ...]


class Aggregator(ABC):
    """Fills a grid from points. Subclass :class:`Reducer` or :class:`Interpolator` rather than this class.

    The class line of an aggregate takes the keyword `name`, what it is called in `aggregate="..."`.
    """

    _registry: ClassVar[Registry[Aggregator]] = Registry("aggregate")

    def __init_subclass__(cls, *, name: str | None = None, **kwargs: Any) -> None:
        """Register an aggregate under its name.

        Args:
            name: what the aggregate is called; left out by the base classes, and by one only used as an object.
            **kwargs: passed on to the next class in line.

        Raises:
            ValueError: when another aggregate already has the name.
        """
        super().__init_subclass__(**kwargs)
        if name is not None:
            Aggregator._registry.add(name, cls)

    @staticmethod
    def parse(aggregate: str | Aggregator, **options: Any) -> Aggregator:
        """Build the aggregate a caller named.

        Args:
            aggregate: a name (`"mean"`, `"tin"`, ...), a percentile written `p<n>` such as `"p95"`, or an
                aggregator, which is returned as it is.
            **options: settings by field name. Those the named aggregate does not have are ignored, so a caller may
                pass every setting it knows of.

        Returns:
            The aggregator.

        Raises:
            ValueError: when the name is not known, or a percentile is not in 0 to 100.

        Examples:
            - A percentile, and a name with a setting:
                ```python
                >>> Aggregator.parse("p95")
                Percentile(q=95.0)
                >>> Aggregator.parse("rbf", kernel="linear")
                Rbf(kernel='linear', smoothing=0.0)

                ```
        """
        if isinstance(aggregate, Aggregator):
            return aggregate
        known = Aggregator._registry.find(aggregate)
        if known is not None:
            wanted = {field.name for field in fields(known)}  # type: ignore[arg-type]  # each is a dataclass
            return known(**{name: value for name, value in options.items() if name in wanted})
        if match := _PERCENTILE.match(aggregate):
            if float(match.group(1)) > 100:
                raise ValueError(f"percentile out of range in {aggregate!r}; expected p0..p100")
            return Percentile(float(match.group(1)))
        raise ValueError(
            f"unknown aggregate {aggregate!r}; expected one of {', '.join(sorted(Aggregator._registry))}, or a "
            "percentile like p95"
        )

    @abstractmethod
    def fill(
        self, records: PointRecords, values: np.ndarray, grid: GridGeometry, window: CellWindow, nodata: float
    ) -> np.ndarray:
        """Return the grid's values as a flat, row-major array.

        Args:
            records: the points.
            values: `(N,)` float64 array of what to grid.
            grid: the grid to fill.
            window: which points count towards each cell; an interpolator ignores it.
            nodata: what to write in a cell that has no value.

        Returns:
            `(ncells,)` float64 array.

        Examples:
            - Whatever the kind of aggregate, the call is the same:
                ```python
                >>> import numpy as np
                >>> from pointclouds.ops.windows import BinWindow
                >>> records = PointRecords(np.array([0.5, 0.6]), np.full(2, 0.5), np.array([4.0, 6.0]))
                >>> grid = GridGeometry.from_extent((0, 0, 2, 1), cell_size=1.0)
                >>> [kind.fill(records, records.z, grid, BinWindow(), -1).tolist() for kind in (Max(), Nearest())]
                [[6.0, -1.0], [4.0, 6.0]]

                ```
        """


class Reducer(Aggregator):
    """An aggregate that turns the values of each group into one number.

    Examples:
        - A reducer works on any grouping, not only on grid cells:
            ```python
            >>> import numpy as np
            >>> heights, tree = np.array([3.0, 9.0, 4.0]), np.array([0, 0, 1])
            >>> Max().reduce(Contributions(tree, heights), ngroups=2).tolist()
            [9.0, 4.0]

            ```
    """

    def fill(
        self, records: PointRecords, values: np.ndarray, grid: GridGeometry, window: CellWindow, nodata: float
    ) -> np.ndarray:
        """Reduce what the window gives each cell.

        Args:
            records: the points.
            values: `(N,)` float64 array of what to grid.
            grid: the grid to fill.
            window: which points count towards each cell.
            nodata: what to write in a cell that has no value.

        Returns:
            `(ncells,)` float64 array, row by row.

        Examples:
            - The window decides which values a cell is given:
                ```python
                >>> import numpy as np
                >>> from pointclouds.ops.windows import RadiusWindow
                >>> records = PointRecords(np.array([0.5]), np.array([0.5]), np.array([4.0]))
                >>> grid = GridGeometry.from_extent((0, 0, 2, 1), cell_size=1.0)
                >>> Max().fill(records, records.z, grid, RadiusWindow(1.0), np.nan).tolist()
                [4.0, 4.0]

                ```
        """
        return self.reduce(window.contributions(records, values, grid), grid.ncells, nodata)

    @abstractmethod
    def reduce(self, contributions: Contributions, ngroups: int, nodata: float = np.nan) -> np.ndarray:
        """Turn the values of each group into one number.

        Args:
            contributions: the values and the group of each.
            ngroups: how many groups there are; a group index is below it.
            nodata: the result for a group with no values.

        Returns:
            `(ngroups,)` float64 array.

        Examples:
            - Two groups, the second empty:
                ```python
                >>> import numpy as np
                >>> Mean().reduce(Contributions(np.array([0, 0]), np.array([1.0, 3.0])), ngroups=2, nodata=-1).tolist()
                [2.0, -1.0]

                ```
        """

    @staticmethod
    def _spread(occupied: np.ndarray, reduced: np.ndarray, nodata: float) -> np.ndarray:
        """Return the reduced values, with `nodata` for every group that has none.

        Args:
            occupied: `(ngroups,)` mask of the groups with values.
            reduced: `(ngroups,)` result; ignored for the groups without.
            nodata: what the groups without get.

        Returns:
            `(ngroups,)` float64 array.
        """
        return np.where(occupied, reduced, float(nodata))


class MergeableReducer(Reducer):
    """A reducer that can be fed the points in parts.

    The points of a part are boiled down to a small state per group, two states combine into one, and the last step
    turns the state into the result. So the whole cloud never has to be in memory at once. A median cannot be had
    this way, which is why not every reducer is mergeable.

    Examples:
        - Two parts give what the whole gives:
            ```python
            >>> import numpy as np
            >>> group, values = np.array([0, 1, 0]), np.array([1.0, 5.0, 2.0])
            >>> first = Mean().partial(Contributions(group[:2], values[:2]), 2)
            >>> second = Mean().partial(Contributions(group[2:], values[2:]), 2)
            >>> Mean().finalize(Mean().combine(first, second), np.nan).tolist()
            [1.5, 5.0]
            >>> Mean().reduce(Contributions(group, values), 2).tolist()
            [1.5, 5.0]

            ```
    """

    @abstractmethod
    def partial(self, contributions: Contributions, ngroups: int) -> State:
        """Boil some of the points down to a state.

        Args:
            contributions: the values of this part and the group of each.
            ngroups: how many groups there are.

        Returns:
            The state, one or more `(ngroups,)` arrays.

        Examples:
            - The state of a mean is a count and a sum:
                ```python
                >>> import numpy as np
                >>> part = Contributions(np.array([0, 0, 1]), np.array([1.0, 3.0, 5.0]))
                >>> count, total = Mean().partial(part, ngroups=2)
                >>> count.tolist(), total.tolist()
                ([2, 1], [4.0, 5.0])

                ```
        """

    @abstractmethod
    def combine(self, first: State, second: State) -> State:
        """Return the state of two parts taken together.

        Args:
            first: the state of one part.
            second: the state of another.

        Returns:
            The state of both, in the same form.

        Examples:
            - The higher of two maxima:
                ```python
                >>> import numpy as np
                >>> first = Max().partial(Contributions(np.array([0]), np.array([3.0])), ngroups=1)
                >>> second = Max().partial(Contributions(np.array([0]), np.array([8.0])), ngroups=1)
                >>> Max().finalize(Max().combine(first, second), np.nan).tolist()
                [8.0]

                ```
        """

    @abstractmethod
    def finalize(self, state: State, nodata: float) -> np.ndarray:
        """Turn the state of all the parts into the result.

        Args:
            state: what the parts combined to.
            nodata: the result for a group with no values.

        Returns:
            `(ngroups,)` float64 array.

        Examples:
            - A count of two and a sum of four:
                ```python
                >>> import numpy as np
                >>> Mean().finalize((np.array([2, 0]), np.array([4.0, 0.0])), nodata=-1).tolist()
                [2.0, -1.0]

                ```
        """

    def reduce(self, contributions: Contributions, ngroups: int, nodata: float = np.nan) -> np.ndarray:
        """Reduce everything at once: one part, finished.

        Args:
            contributions: the values and the group of each.
            ngroups: how many groups there are.
            nodata: the result for a group with no values.

        Returns:
            `(ngroups,)` float64 array.

        Examples:
            - The same as `partial` followed by `finalize`:
                ```python
                >>> import numpy as np
                >>> Count().reduce(Contributions(np.array([0, 0, 1]), np.zeros(3)), ngroups=2).tolist()
                [2.0, 1.0]

                ```
        """
        return self.finalize(self.partial(contributions, ngroups), nodata)


@dataclass(frozen=True)
class Count(MergeableReducer, name="count"):
    """How many values each group has. An empty group honestly has zero, so `nodata` is never used.

    Examples:
        - Three values, none, and one:
            ```python
            >>> import numpy as np
            >>> found = Contributions(np.array([0, 0, 0, 2]), np.array([1.0, 2.0, 6.0, 4.0]))
            >>> Count().reduce(found, 3).tolist()
            [3.0, 0.0, 1.0]

            ```
    """

    def partial(self, contributions: Contributions, ngroups: int) -> State:
        """Count the values of each group.

        Args:
            contributions: the values of this part and the group of each.
            ngroups: how many groups there are.

        Returns:
            One array: the count of each group.
        """
        return (np.bincount(contributions.group, minlength=ngroups),)

    def combine(self, first: State, second: State) -> State:
        """Add the counts.

        Args:
            first: the state of one part.
            second: the state of another.

        Returns:
            The state of both, in the same form.
        """
        return (first[0] + second[0],)

    def finalize(self, state: State, nodata: float) -> np.ndarray:
        """Return the counts as floats.

        Args:
            state: what the parts combined to.
            nodata: the result for a group with no values.

        Returns:
            `(ngroups,)` float64 array.
        """
        return state[0].astype(np.float64)


@dataclass(frozen=True)
class Mean(MergeableReducer, name="mean"):
    """The mean of each group.

    Examples:
        - The middle group has no values:
            ```python
            >>> import numpy as np
            >>> found = Contributions(np.array([0, 0, 0, 2]), np.array([1.0, 2.0, 6.0, 4.0]))
            >>> Mean().reduce(found, 3).tolist()
            [3.0, nan, 4.0]

            ```
    """

    def partial(self, contributions: Contributions, ngroups: int) -> State:
        """Count and sum the values of each group.

        Args:
            contributions: the values of this part and the group of each.
            ngroups: how many groups there are.

        Returns:
            Two arrays: the count and the sum of each group.
        """
        group, values, _ = contributions
        return np.bincount(group, minlength=ngroups), np.bincount(group, weights=values, minlength=ngroups)

    def combine(self, first: State, second: State) -> State:
        """Add the counts and the sums.

        Args:
            first: the state of one part.
            second: the state of another.

        Returns:
            The state of both, in the same form.
        """
        return first[0] + second[0], first[1] + second[1]

    def finalize(self, state: State, nodata: float) -> np.ndarray:
        """Divide the sums by the counts.

        Args:
            state: what the parts combined to.
            nodata: the result for a group with no values.

        Returns:
            `(ngroups,)` float64 array.
        """
        count, total = state
        return self._spread(count > 0, total / np.maximum(count, 1), nodata)


class _Extreme(MergeableReducer):
    """What the minimum and the maximum share: which one is wanted, and the value that never wins."""

    _pick: ClassVar[np.ufunc]
    _start: ClassVar[float]

    def partial(self, contributions: Contributions, ngroups: int) -> State:
        """Find the extreme value of each group, and whether the group has any.

        Args:
            contributions: the values of this part and the group of each.
            ngroups: how many groups there are.

        Returns:
            Two arrays: whether the group has values, and its extreme.
        """
        reduced = np.full(ngroups, self._start)
        self._pick.at(reduced, contributions.group, contributions.values)
        return np.bincount(contributions.group, minlength=ngroups) > 0, reduced

    def combine(self, first: State, second: State) -> State:
        """Keep the more extreme of the two.

        Args:
            first: the state of one part.
            second: the state of another.

        Returns:
            The state of both, in the same form.
        """
        return first[0] | second[0], self._pick(first[1], second[1])

    def finalize(self, state: State, nodata: float) -> np.ndarray:
        """Return the extreme values.

        Args:
            state: what the parts combined to.
            nodata: the result for a group with no values.

        Returns:
            `(ngroups,)` float64 array.
        """
        occupied, reduced = state
        return self._spread(occupied, reduced, nodata)


@dataclass(frozen=True)
class Min(_Extreme, name="min"):
    """The lowest value of each group.

    Examples:
        - The lowest of each group, and a marker for the empty one:
            ```python
            >>> import numpy as np
            >>> found = Contributions(np.array([0, 0, 0, 2]), np.array([1.0, 2.0, 6.0, 4.0]))
            >>> Min().reduce(found, 3, nodata=-1).tolist()
            [1.0, -1.0, 4.0]

            ```
    """

    _pick: ClassVar[np.ufunc] = np.minimum
    _start: ClassVar[float] = np.inf


@dataclass(frozen=True)
class Max(_Extreme, name="max"):
    """The highest value of each group.

    Examples:
        - The highest of each group, and a marker for the empty one:
            ```python
            >>> import numpy as np
            >>> found = Contributions(np.array([0, 0, 0, 2]), np.array([1.0, 2.0, 6.0, 4.0]))
            >>> Max().reduce(found, 3, nodata=-1).tolist()
            [6.0, -1.0, 4.0]

            ```
    """

    _pick: ClassVar[np.ufunc] = np.maximum
    _start: ClassVar[float] = -np.inf


@dataclass(frozen=True)
class Idw(MergeableReducer, name="idw"):
    """The mean of each group, each value weighted by the inverse of its distance to the group's centre.

    Examples:
        - A value 1 away counts three times as much as one 3 away:
            ```python
            >>> import numpy as np
            >>> found = Contributions(np.array([0, 0]), np.array([10.0, 20.0]), distance=np.array([1.0, 3.0]))
            >>> Idw().reduce(found, 1).round(6).tolist()
            [12.5]

            ```
    """

    def partial(self, contributions: Contributions, ngroups: int) -> State:
        """Sum the weights and the weighted values of each group.

        Args:
            contributions: the values of this part and the group of each.
            ngroups: how many groups there are.

        Returns:
            Two arrays: the sum of the weights and of the weighted values.

        Raises:
            ValueError: when the contributions have no distances.
        """
        group, values, distance = contributions
        if distance is None:
            raise ValueError("idw weighs by distance to the cell centre, and these groups have none")
        weight = 1.0 / np.maximum(distance, _NEAREST_DISTANCE)
        return (
            np.bincount(group, weights=weight, minlength=ngroups),
            np.bincount(group, weights=weight * values, minlength=ngroups),
        )

    def combine(self, first: State, second: State) -> State:
        """Add the weights and the weighted sums.

        Args:
            first: the state of one part.
            second: the state of another.

        Returns:
            The state of both, in the same form.
        """
        return first[0] + second[0], first[1] + second[1]

    def finalize(self, state: State, nodata: float) -> np.ndarray:
        """Divide the weighted sums by the weights.

        Args:
            state: what the parts combined to.
            nodata: the result for a group with no values.

        Returns:
            `(ngroups,)` float64 array.
        """
        weight, weighted = state
        occupied = weight > 0
        return self._spread(occupied, weighted / np.where(occupied, weight, 1.0), nodata)


@dataclass(frozen=True)
class Stdev(Reducer, name="stdev"):
    """The population standard deviation of each group.

    Examples:
        - One value has no spread:
            ```python
            >>> import numpy as np
            >>> found = Contributions(np.array([0, 0, 0, 2]), np.array([1.0, 2.0, 6.0, 4.0]))
            >>> Stdev().reduce(found, 3).round(3).tolist()
            [2.16, nan, 0.0]

            ```
    """

    def reduce(self, contributions: Contributions, ngroups: int, nodata: float = np.nan) -> np.ndarray:
        """Take the mean first and the deviations from it second.

        The usual one-pass form subtracts two large sums, which loses every digit for projected elevations near 1e9.
        This one does not, and cannot come out negative.

        Args:
            contributions: the values and the group of each.
            ngroups: how many groups there are.
            nodata: the result for a group with no values.

        Returns:
            `(ngroups,)` float64 array.
        """
        group, values, _ = contributions
        count = np.bincount(group, minlength=ngroups)
        deviation = values - Mean().reduce(contributions, ngroups, 0.0)[group]
        squares = np.bincount(group, weights=deviation * deviation, minlength=ngroups)
        return self._spread(count > 0, np.sqrt(squares / np.maximum(count, 1)), nodata)


@dataclass(frozen=True)
class Percentile(Reducer, name="median"):
    """A percentile of each group, interpolated linearly between values as `np.percentile` does.

    Attributes:
        q: which one, from 0 to 100. The default is the median.

    Examples:
        - The median of each group, and the value nine tenths of the way up:
            ```python
            >>> import numpy as np
            >>> found = Contributions(np.array([0, 0, 0, 1]), np.array([1.0, 2.0, 6.0, 4.0]))
            >>> Percentile().reduce(found, 2).tolist(), Percentile(90).reduce(found, 2).round(1).tolist()
            ([2.0, 4.0], [5.2, 4.0])

            ```
    """

    q: float = 50.0

    def __post_init__(self) -> None:
        """Check the percentile.

        Raises:
            ValueError: when it is not in 0 to 100.
        """
        if not 0.0 <= self.q <= 100.0:
            raise ValueError(f"percentile out of range: {self.q}; expected 0..100")

    def reduce(self, contributions: Contributions, ngroups: int, nodata: float = np.nan) -> np.ndarray:
        """Sort the values by group, then take the percentile of each run.

        Args:
            contributions: the values and the group of each.
            ngroups: how many groups there are.
            nodata: the result for a group with no values.

        Returns:
            `(ngroups,)` float64 array.
        """
        reduced = np.full(ngroups, float(nodata))
        order = np.argsort(contributions.group, kind="stable")
        group, values = contributions.group[order], contributions.values[order]
        occupied, starts = np.unique(group, return_index=True)
        for index, run in zip(occupied, np.split(values, starts[1:]), strict=False):
            reduced[index] = np.percentile(run, self.q)
        return reduced


class Interpolator(Aggregator):
    """An aggregate that fits a surface to every point and reads it at each cell centre."""

    def fill(
        self, records: PointRecords, values: np.ndarray, grid: GridGeometry, window: CellWindow, nodata: float
    ) -> np.ndarray:
        """Read the surface at the cell centres. With no points there is no surface, and every cell is `nodata`.

        Args:
            records: the points.
            values: `(N,)` float64 array of what to grid.
            grid: the grid to fill.
            window: which points count towards each cell.
            nodata: what to write in a cell that has no value.

        Returns:
            `(ncells,)` float64 array, row by row.

        Raises:
            ValueError: when a point has an x or y that is not finite; a surface through every point needs them all.

        Examples:
            - A cell no point lands in has a value too:
                ```python
                >>> import numpy as np
                >>> from pointclouds.ops.windows import BinWindow
                >>> records = PointRecords(np.array([0.5]), np.array([0.5]), np.array([4.0]))
                >>> grid = GridGeometry.from_extent((0, 0, 3, 1), cell_size=1.0)
                >>> Nearest().fill(records, records.z, grid, BinWindow(), np.nan).tolist()
                [4.0, 4.0, 4.0]

                ```
        """
        if not len(records):
            return np.full(grid.ncells, float(nodata))
        records.require_finite(("x", "y"))
        points = np.column_stack([records.x, records.y])
        return self.sample(points, values, np.column_stack(grid.centres()), float(nodata))

    @abstractmethod
    def sample(self, points: np.ndarray, values: np.ndarray, targets: np.ndarray, nodata: float) -> np.ndarray:
        """Fit the surface and read it.

        Args:
            points: `(N, 2)` x/y of the points; at least one.
            values: `(N,)` float64 value at each point.
            targets: `(M, 2)` x/y to read the surface at.
            nodata: the result where the surface has no value.

        Returns:
            `(M,)` float64 array.

        Examples:
            - Between two points, on the triangles joining them to a third:
                ```python
                >>> import numpy as np
                >>> points, values = np.array([[0.0, 0.0], [2.0, 0.0], [0.0, 2.0]]), np.array([0.0, 10.0, 0.0])
                >>> Tin().sample(points, values, np.array([[1.0, 0.0]]), np.nan).tolist()
                [5.0]

                ```
        """


@dataclass(frozen=True)
class Nearest(Interpolator, name="nn"):
    """The value of the nearest point.

    Examples:
        - Each target takes the value of the point it is closest to:
            ```python
            >>> import numpy as np
            >>> points, values = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]), np.array([1.0, 2.0, 3.0])
            >>> Nearest().sample(points, values, np.array([[0.1, 0.0], [0.1, 9.0]]), np.nan).tolist()
            [1.0, 3.0]

            ```
    """

    def sample(self, points: np.ndarray, values: np.ndarray, targets: np.ndarray, nodata: float) -> np.ndarray:
        """Look up the nearest point to each target; every target has one.

        Args:
            points: `(N, 2)` x/y of the points.
            values: `(N,)` value at each point.
            targets: `(M, 2)` x/y to read the surface at.
            nodata: the result where the surface has no value.

        Returns:
            `(M,)` float64 array.
        """
        _, nearest = SpatialIndex(points).nearest(targets)
        return values[nearest]


@dataclass(frozen=True)
class Tin(Interpolator, name="tin"):
    """Linear interpolation on the triangles joining the points; no value outside their convex hull.

    Examples:
        - Half way along an edge, and outside the triangle:
            ```python
            >>> import numpy as np
            >>> points, values = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]), np.array([1.0, 2.0, 3.0])
            >>> Tin().sample(points, values, np.array([[0.5, 0.0], [9.0, 9.0]]), np.nan).tolist()
            [1.5, nan]

            ```
    """

    def sample(self, points: np.ndarray, values: np.ndarray, targets: np.ndarray, nodata: float) -> np.ndarray:
        """Interpolate within each triangle. Points that cannot be triangulated give no surface at all.

        Args:
            points: `(N, 2)` x/y of the points.
            values: `(N,)` value at each point.
            targets: `(M, 2)` x/y to read the surface at.
            nodata: the result where the surface has no value.

        Returns:
            `(M,)` float64 array.
        """
        from scipy.interpolate import LinearNDInterpolator
        from scipy.spatial import QhullError

        # Qhull decides by the squares of the coordinates. At a northing of 5.6 million those are so large that near
        # points can no longer be told apart, and it leaves them out without a word; around zero they keep their digits.
        corner = points.min(axis=0)
        try:
            return LinearNDInterpolator(points - corner, values, fill_value=nodata)(targets - corner)
        except QhullError:  # fewer than three points, or all on one line
            return np.full(len(targets), nodata)


@dataclass(frozen=True)
class Rbf(Interpolator, name="rbf"):
    """A smooth surface through the points, made of radial basis functions.

    Attributes:
        kernel: the :class:`scipy.interpolate.RBFInterpolator` kernel. Only those without a shape parameter can be
            used: `"thin_plate_spline"`, `"linear"`, `"cubic"` and `"quintic"`.
        smoothing: `0.0` passes through every point; larger values follow them more loosely.

    Examples:
        - The surface passes through the points and goes on beyond them:
            ```python
            >>> import numpy as np
            >>> points, values = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]), np.array([1.0, 2.0, 3.0])
            >>> Rbf().sample(points, values, np.array([[1.0, 0.0], [2.0, 0.0]]), np.nan).round(6).tolist()
            [2.0, 3.0]

            ```
    """

    kernel: str = "thin_plate_spline"
    smoothing: float = 0.0

    def sample(self, points: np.ndarray, values: np.ndarray, targets: np.ndarray, nodata: float) -> np.ndarray:
        """Solve for the surface and evaluate it.

        Args:
            points: `(N, 2)` x/y of the points.
            values: `(N,)` value at each point.
            targets: `(M, 2)` x/y to read the surface at.
            nodata: the result where the surface has no value.

        Returns:
            `(M,)` float64 array.
        """
        from numpy.linalg import LinAlgError
        from scipy.interpolate import RBFInterpolator

        try:
            surface = RBFInterpolator(points, values, kernel=self.kernel, smoothing=self.smoothing)
        except LinAlgError:
            # Points sharing an x/y, routine in LiDAR, make the exact system singular. Like points that cannot be
            # triangulated, they give no surface.
            return np.full(len(targets), nodata)
        sampled = surface(targets)
        return np.where(np.isfinite(sampled), sampled, nodata)
