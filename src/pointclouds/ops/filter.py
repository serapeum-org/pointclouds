"""Keep the points whose attributes match.

:class:`AttributeIn` asks for certain values and :class:`AttributeRange` for a range of them, on any column a cloud
carries, the coordinates included. Several conditions are joined by :class:`~pointclouds.ops.base.AllOf`.
:meth:`AttributeSelector.matching` builds the whole condition from the keywords
:meth:`~pointclouds.points.PointCloud.filter` takes.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from pointclouds.errors import MissingDimensionError
from pointclouds.ops.base import AllOf, Scope, Selector
from pointclouds.ops.clip import InBBox
from pointclouds.records import PointRecords
from pointclouds.schema import STANDARD

__all__ = ["AttributeIn", "AttributeRange", "AttributeSelector"]


class AttributeSelector(Selector, scope=Scope.POINT):
    """A selector that decides by the values of one column."""

    name: str

    @staticmethod
    def parse(name: str, wanted: Any, dtype: np.dtype) -> AttributeSelector:
        """Build the condition a caller wrote as one value.

        A tuple `(low, high)` is a range when the column holds fractions, where asking for two exact values makes no
        sense, and on any column when one end is `None`. Everything else is a value, or an iterable of values, to
        keep; so on a column of whole numbers `(2, 5)` means "2 or 5", as `[2, 5]` does.

        Args:
            name: the column.
            wanted: the value, values or range.
            dtype: the column's dtype.

        Returns:
            The selector.

        Raises:
            ValueError: when a range is inverted or an end of it is `NaN`.

        Examples:
            - The same tuple on a class code and on a height:
                ```python
                >>> import numpy as np
                >>> AttributeSelector.parse("classification", (2, 5), np.dtype(np.uint8))
                AttributeIn(name='classification', values=(2, 5))
                >>> AttributeSelector.parse("z", (2, 5), np.dtype(np.float64))
                AttributeRange(name='z', low=2.0, high=5.0)
                >>> AttributeSelector.parse("intensity", (100, None), np.dtype(np.uint16))
                AttributeRange(name='intensity', low=100.0, high=inf)

                ```
        """
        if isinstance(wanted, tuple) and len(wanted) == 2 and (dtype.kind == "f" or None in wanted):
            return AttributeRange(name, *wanted)
        return AttributeIn(name, wanted)

    @staticmethod
    def matching(criteria: Mapping[str, Any], records: PointRecords, bbox: Any = None) -> AllOf:
        """Build the condition that every given criterion holds.

        Args:
            criteria: dimension name to what to keep; see :meth:`parse`. One that is `None` is ignored.
            records: the points it is for, whose columns decide what a tuple means.
            bbox: an extent the points must also be in, or `None`.

        Returns:
            The conjunction. With nothing given it keeps every point.

        Raises:
            ValueError: when `bbox` or a range is malformed.

        Examples:
            - One criterion that is given and one that is not:
                ```python
                >>> import numpy as np
                >>> records = PointRecords(np.zeros(1), np.zeros(1), np.zeros(1), {"classification": [2]})
                >>> AttributeSelector.matching({"classification": 2, "intensity": None}, records).parts
                (AttributeIn(name='classification', values=(2,)),)

                ```
        """
        parts: list[Selector] = [
            AttributeSelector.parse(name, wanted, records.get(name).dtype)
            for name, wanted in criteria.items()
            if wanted is not None
        ]
        if bbox is not None:
            parts.append(InBBox(bbox))
        return AllOf(tuple(parts))

    def _values(self, records: PointRecords) -> np.ndarray | None:
        """Return the column to test, or `None` when there is nothing to decide.

        A cloud with no points is never refused: it may have lost a column it once had, and a selection that
        matched nothing must not become an error for the next filter in line.

        Args:
            records: the points to choose from.

        Returns:
            The `(N,)` column, or `None` for a table with no points.

        Raises:
            MissingDimensionError: when the points do not carry this standard dimension.
            UnknownDimensionError: when the name is neither a column nor a standard dimension.
            ValueError: when the column holds several values per point.
        """
        if not len(records):
            return None
        if self.name not in records and self.name in STANDARD:
            raise MissingDimensionError(f"cannot filter on {self.name!r}: this cloud carries no {self.name} data")
        values = records.column(self.name)
        if values.ndim != 1:
            raise ValueError(f"cannot filter on {self.name!r}: it holds {values.shape[1:]} values per point, not one")
        return values


@dataclass(frozen=True)
class AttributeIn(AttributeSelector, kind="filter.in"):
    """Keeps the points whose value is one of those given.

    Attributes:
        name: the column to test, in any case.
        values: a value, or any iterable of them; held as a sorted tuple without repeats.

    Examples:
        - Ground and buildings:
            ```python
            >>> import numpy as np
            >>> records = PointRecords(np.arange(4.0), np.zeros(4), np.zeros(4), {"classification": [2, 5, 2, 6]})
            >>> AttributeIn("classification", {2, 6}).select(records).tolist()
            [True, False, True, True]

            ```
        - How the values were listed makes no difference:
            ```python
            >>> AttributeIn("Classification", [6, 2, 2]) == AttributeIn("classification", (2, 6))
            True

            ```
    """

    name: str
    values: Any

    def __post_init__(self) -> None:
        """Hold the name in lower case and the values as a sorted tuple."""
        wanted = self.values
        if isinstance(wanted, Iterable) and not isinstance(wanted, np.ndarray):
            wanted = list(wanted)  # NumPy takes a set or a generator for one object, not for its values
        object.__setattr__(self, "name", self.name.lower())
        object.__setattr__(self, "values", tuple(np.unique(np.asarray(wanted)).tolist()))

    def select(self, records: PointRecords) -> np.ndarray:
        """Return the mask of points whose value is wanted.

        Args:
            records: the points to choose from.

        Returns:
            `(N,)` boolean mask of the points to keep.
        """
        values = self._values(records)
        return np.zeros(0, dtype=bool) if values is None else np.isin(values, np.asarray(self.values))


@dataclass(frozen=True)
class AttributeRange(AttributeSelector, kind="filter.range"):
    """Keeps the points whose value lies in a range, both ends included.

    A `NaN` value is in no range.

    Attributes:
        name: the column to test, in any case; `z` for a height range.
        low: the lowest value to keep; `None` for no lower end.
        high: the highest value to keep; `None` for no upper end.

    Examples:
        - A slice of heights, and everything above a height:
            ```python
            >>> import numpy as np
            >>> records = PointRecords(np.zeros(4), np.zeros(4), np.array([1.0, 2.0, 5.0, 9.0]))
            >>> AttributeRange("z", 2, 5).select(records).tolist()
            [False, True, True, False]
            >>> AttributeRange("z", low=5).select(records).tolist()
            [False, False, True, True]

            ```
    """

    name: str
    low: float | None = None
    high: float | None = None

    def __post_init__(self) -> None:
        """Hold the name in lower case and the ends as floats, an open end as an infinite one.

        Raises:
            ValueError: when the range is inverted or an end is `NaN`.
        """
        low = -math.inf if self.low is None else float(self.low)
        high = math.inf if self.high is None else float(self.high)
        if math.isnan(low) or math.isnan(high) or low > high:
            raise ValueError(f"the range for {self.name!r} needs low <= high; got ({self.low}, {self.high})")
        object.__setattr__(self, "name", self.name.lower())
        object.__setattr__(self, "low", low)
        object.__setattr__(self, "high", high)

    def select(self, records: PointRecords) -> np.ndarray:
        """Return the mask of points whose value is in the range.

        Args:
            records: the points to choose from.

        Returns:
            `(N,)` boolean mask of the points to keep.
        """
        values = self._values(records)
        return np.zeros(0, dtype=bool) if values is None else (values >= self.low) & (values <= self.high)
