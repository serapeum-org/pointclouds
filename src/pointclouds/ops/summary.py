"""Describe a cloud in numbers, and look for the usual problems in it.

:meth:`~pointclouds.points.PointCloud.describe` returns a :class:`CloudSummary` and
:meth:`~pointclouds.points.PointCloud.check` the :class:`Problem` list of an :class:`Inspector`.
"""

from __future__ import annotations

import math
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, fields

import numpy as np

from pointclouds.ops.aggregate import Count, Max, Mean, Min, Stdev
from pointclouds.ops.base import require_positive
from pointclouds.ops.windows import Contributions
from pointclouds.records import PointRecords

__all__ = ["CloudSummary", "ColumnSummary", "Inspector", "Problem"]


@dataclass(frozen=True)
class ColumnSummary:
    """The statistics of one column. A `NaN` value is left out of all of them.

    Attributes:
        dtype: what the column is stored as.
        count: how many values there are.
        minimum: the lowest value; this and the rest are `NaN` when there are no values.
        maximum: the highest value.
        mean: the mean.
        stdev: the population standard deviation.
    """

    dtype: np.dtype
    count: int
    minimum: float
    maximum: float
    mean: float
    stdev: float

    def cells(self) -> tuple[str, ...]:
        """Return the values as text, with as many decimals as the spread of the column makes worth reading.

        Returns:
            One text per field, in order. The standard deviation has four significant digits and the others as many
            decimals as it has, so two northings that differ by a metre look different. A whole number stays one.

        Examples:
            - Six digits would have shown both ends of this column as `5.612e+06`:
                ```python
                >>> import numpy as np
                >>> ColumnSummary(np.dtype("f8"), 3, 5612000.5, 5612004.25, 5612002.0, 1.632993).cells()
                ('float64', '3', '5612000.500', '5612004.250', '5612002.000', '1.633')

                ```
        """
        numbers = (self.minimum, self.maximum, self.mean, self.stdev)
        if self.stdev > 0 and max(map(abs, numbers)) < 1e15:
            decimals = min(max(3 - math.floor(math.log10(self.stdev)), 0), 9)
            texts = [str(int(n)) if self.dtype.kind in "biu" and n == int(n) else f"{n:.{decimals}f}" for n in numbers]
        else:
            texts = [f"{number:.12g}" for number in numbers]
        return str(self.dtype), str(self.count), *texts


class CloudSummary(Mapping[str, ColumnSummary]):
    """The statistics of every column of a cloud, by name. Printed, it is a table.

    A column with several values per point has a row for each, named `rotation[0]`, `rotation[1]` and so on.

    Examples:
        - One number, and the whole table:
            ```python
            >>> import numpy as np
            >>> summary = CloudSummary(PointRecords(np.arange(3.0), np.zeros(3), np.ones(3), {"intensity": [1, 2, 9]}))
            >>> summary["intensity"].mean, list(summary)
            (4.0, ['x', 'y', 'z', 'intensity'])
            >>> print(summary)
            column     dtype    count  minimum  maximum    mean   stdev
            x          float64      3   0.0000   2.0000  1.0000  0.8165
            y          float64      3        0        0       0       0
            z          float64      3        1        1       1       0
            intensity  uint16       3        1        9       4   3.559

            ```
    """

    def __init__(self, records: PointRecords) -> None:
        """Work out the statistics.

        Args:
            records: the points.
        """
        self._columns: dict[str, ColumnSummary] = {}
        for name in records.names:
            values = records.column(name)
            if values.ndim == 1:
                self._columns[name] = self._summarise(values)
                continue
            for position, component in enumerate(values.reshape(len(values), math.prod(values.shape[1:])).T):
                self._columns[f"{name}[{position}]"] = self._summarise(component)

    @staticmethod
    def _summarise(values: np.ndarray) -> ColumnSummary:
        """Return the statistics of one array: the reducers of the gridder, on a single group."""
        numbers = values.astype(np.float64)
        numbers = numbers[~np.isnan(numbers)]
        whole = Contributions(np.zeros(len(numbers), dtype=np.int64), numbers)
        count, *rest = (float(reducer.reduce(whole, 1)[0]) for reducer in (Count(), Min(), Max(), Mean(), Stdev()))
        return ColumnSummary(values.dtype, int(count), *rest)

    def __getitem__(self, name: str) -> ColumnSummary:
        """Return the statistics of a column."""
        return self._columns[name]

    def __iter__(self) -> Iterator[str]:
        """Go through the column names, in table order."""
        return iter(self._columns)

    def __len__(self) -> int:
        """How many columns are described."""
        return len(self._columns)

    def __str__(self) -> str:
        """Lay the statistics out as a table."""
        rows = [["column", *(field.name for field in fields(ColumnSummary))]]
        for name, column in self.items():
            rows.append([name, *column.cells()])
        widths = [max(map(len, column)) for column in zip(*rows, strict=True)]
        lines = []
        for row in rows:
            cells = [
                cell.ljust(w) if i < 2 else cell.rjust(w) for i, (cell, w) in enumerate(zip(row, widths, strict=True))
            ]
            lines.append("  ".join(cells).rstrip())
        return "\n".join(lines)

    def __repr__(self) -> str:
        """Show the table, so that it is what an interactive session prints."""
        return str(self)


@dataclass(frozen=True)
class Problem:
    """Something about a cloud that is probably not meant.

    Attributes:
        kind: which check found it: `"duplicates"`, `"returns"`, `"crs"` or `"scale"`.
        count: how many points it concerns.
        message: what is wrong, in words.
    """

    kind: str
    count: int
    message: str


@dataclass(frozen=True)
class Inspector:
    """Looks for the usual problems in a cloud.

    Attributes:
        scale: the resolution the coordinates should sit on, such as `0.001`, in CRS units. `None` leaves that check
            out.

    Examples:
        - A repeated point and no CRS:
            ```python
            >>> import numpy as np
            >>> records = PointRecords(np.array([1.0, 2.0, 1.0]), np.zeros(3), np.zeros(3))
            >>> [problem.kind for problem in Inspector().inspect(records)]
            ['duplicates', 'crs']

            ```
    """

    scale: float | None = None

    def __post_init__(self) -> None:
        """Check the scale.

        Raises:
            ValueError: when it is given and is not a positive, finite number.
        """
        if self.scale is not None:
            object.__setattr__(self, "scale", require_positive("scale", self.scale))

    def inspect(self, records: PointRecords) -> tuple[Problem, ...]:
        """Run every check.

        Args:
            records: the points.

        Returns:
            What was found, in a fixed order; empty when nothing was.
        """
        found = {
            "duplicates": (self._duplicates(records), "point(s) at exactly the place of another"),
            "returns": (self._returns(records), "point(s) with a return number above their number of returns"),
            "crs": (0 if records.crs else len(records), "point(s) in no known CRS; set one with crs="),
            "scale": (self._off_scale(records), f"point(s) with a coordinate off the {self.scale} grid"),
        }
        return tuple(Problem(kind, n, f"{n} {message}") for kind, (n, message) in found.items() if n)

    @staticmethod
    def _duplicates(records: PointRecords) -> int:
        """Count the points that repeat the x, y and z of another, leaving the first of each place out."""
        if not len(records):
            return 0
        places = records.stack()[np.lexsort((records.x, records.y, records.z))]
        return int((np.diff(places, axis=0) == 0).all(axis=1).sum())

    @staticmethod
    def _returns(records: PointRecords) -> int:
        """Count the points whose pulse returned fewer times than their own return number."""
        if not {"return_number", "number_of_returns"} <= set(records.names):
            return 0
        return int((records.column("return_number") > records.column("number_of_returns")).sum())

    def _off_scale(self, records: PointRecords) -> int:
        """Count the points with a coordinate that is not a whole number of steps from the others.

        A file's grid need not pass through zero, so where it lies is taken from the points: it is the remainder most
        of them share.
        """
        if self.scale is None or not len(records):
            return 0
        off = np.zeros(len(records), dtype=bool)
        for axis in (records.x, records.y, records.z):
            remainder = (axis / self.scale) % 1.0
            shared, counts = np.unique(np.round(remainder, 2) % 1.0, return_counts=True)
            distance = np.abs(remainder - shared[int(np.argmax(counts))])
            off |= np.minimum(distance, 1.0 - distance) > 0.02
        return int(off.sum())
