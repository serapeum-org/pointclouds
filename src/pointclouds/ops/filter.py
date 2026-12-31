"""Keep the points whose attributes match.

:class:`AttributeIn` is one condition; several are joined by :class:`~pointclouds.ops.base.AllOf`.
:meth:`AttributeSelector.matching` builds the whole condition from the keywords
:meth:`~pointclouds.points.PointCloud.filter` takes.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from pointclouds.errors import MissingDimensionError
from pointclouds.ops.base import AllOf, Scope, Selector
from pointclouds.ops.clip import InBBox
from pointclouds.records import PointRecords
from pointclouds.schema import STANDARD

__all__ = ["AttributeIn", "AttributeSelector"]


class AttributeSelector(Selector, scope=Scope.POINT):
    """A selector that decides by the values of one column."""

    name: str

    @staticmethod
    def matching(criteria: Mapping[str, Any], bbox: Any = None) -> AllOf:
        """Build the condition that every given criterion holds.

        Args:
            criteria: dimension name to the value, or the values, to keep. One that is `None` is ignored.
            bbox: an extent the points must also be in, or `None`.

        Returns:
            The conjunction. With nothing given it keeps every point.

        Raises:
            ValueError: when `bbox` is malformed.

        Examples:
            - One criterion that is given and one that is not:
                ```python
                >>> AttributeSelector.matching({"classification": 2, "intensity": None}).parts
                (AttributeIn(name='classification', values=(2,)),)

                ```
        """
        parts: list[Selector] = [AttributeIn(name, wanted) for name, wanted in criteria.items() if wanted is not None]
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
        """Return the mask of points whose value is wanted."""
        values = self._values(records)
        return np.zeros(0, dtype=bool) if values is None else np.isin(values, np.asarray(self.values))
