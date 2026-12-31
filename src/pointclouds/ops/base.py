"""What every step that turns one point table into another has in common.

An :class:`Operation` maps a :class:`~pointclouds.records.PointRecords` to a new one. It is a value: a small frozen
object holding its parameters and no data, so it can be stored, compared, written to JSON and sent to another process.
There are four families, by what the step does to the table:

- :class:`Selector` keeps some of the points (a filter, a clip, a thinning).
- :class:`Annotator` adds columns and keeps every point (a classification, a height above ground).
- :class:`Transform` changes the coordinates (a reprojection).
- :class:`Resampler` returns points that were not in the input (the centre of each voxel).

Each operation also says how much of a cloud it needs, as a :class:`Scope`, which decides how it may be run.

A new operation is a frozen dataclass on one of the families. Its class line names it and states its scope:

```python
@dataclass(frozen=True)
class Above(Selector, kind="filter.above", scope=Scope.POINT):
    height: float

    def select(self, records):
        return records.z > self.height
```

A parameter that can be given in several forms (a box as a tuple or a `BBox`, a CRS as a code or an object) is brought
to one hashable form in `__post_init__`, so that an operation read back from a spec equals the one that was written.

A package that ships operations advertises them in the entry-point group `pointclouds.operations`, each under its
kind; they are then found by :meth:`Operation.from_spec` without being imported first.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections.abc import Iterable, Mapping
from dataclasses import MISSING, dataclass, fields
from enum import Enum
from typing import Any, ClassVar

import numpy as np
from pyproj import CRS

from pointclouds._registry import Registry
from pointclouds.geometry import BBox
from pointclouds.records import PointRecords

__all__ = ["AllOf", "Annotator", "Not", "Operation", "Resampler", "Scope", "Selector", "Transform"]

#: How a number JSON has no spelling for is written in a spec.
_NON_FINITE = {"inf": math.inf, "-inf": -math.inf, "nan": math.nan}


def require_positive(name: str, value: float | None) -> float:
    """Return a size, radius or distance as a float, refusing one no operation could use.

    Args:
        name: the parameter's name, for the message.
        value: the number given, or `None` when the caller left out one that is needed.

    Returns:
        The number.

    Raises:
        ValueError: when it is not a positive, finite number.

    Examples:
        - A radius of zero is refused by name:
            ```python
            >>> require_positive("radius", 0)
            Traceback (most recent call last):
                ...
            ValueError: radius must be a positive, finite number; got 0

            ```
    """
    if value is None or not (math.isfinite(value) and value > 0):
        raise ValueError(f"{name} must be a positive, finite number; got {value!r}")
    return float(value)


class Scope(Enum):
    """How much of a cloud an operation has to see to decide one point.

    Attributes:
        POINT: the point alone. The operation gives the same result chunk by chunk as on the whole cloud.
        LOCAL: the points within :attr:`Operation.halo` of it. The operation may run tile by tile, each tile
            widened by that distance.
        GLOBAL: the whole cloud.

    Examples:
        - The scope of several steps together is the widest among them:
            ```python
            >>> Scope.widest([Scope.POINT, Scope.LOCAL, Scope.POINT])
            <Scope.LOCAL: 'local'>

            ```
    """

    POINT = "point"
    LOCAL = "local"
    GLOBAL = "global"

    @classmethod
    def widest(cls, scopes: Iterable[Scope]) -> Scope:
        """Return the scope that covers every given one.

        Args:
            scopes: the scopes to cover.

        Returns:
            The widest of them; `POINT` when there are none, since no step needs nothing.

        Examples:
            - One step that needs the whole cloud decides for all:
                ```python
                >>> Scope.widest([Scope.POINT, Scope.GLOBAL]).value
                'global'
                >>> Scope.widest([]).value
                'point'

                ```
        """
        return max(scopes, key=list(cls).index, default=cls.POINT)


class Operation(ABC):
    """A step from one point table to another, held as a value.

    Subclass one of the families rather than this class. The class line takes two keywords: `kind`, the name the
    operation is stored under, and `scope`, a :class:`Scope` (`GLOBAL`, which is always safe, unless stated).

    Attributes:
        kind: the name the operation is stored under in a spec, such as `"crop.bbox"`.

    Examples:
        - An operation compares by its parameters and survives being written down:
            ```python
            >>> from pointclouds.ops.clip import InBBox
            >>> crop = InBBox((0, 0, 10, 10))
            >>> crop.to_spec()
            {'type': 'crop.bbox', 'bbox': [0.0, 0.0, 10.0, 10.0]}
            >>> Operation.from_spec(crop.to_spec()) == crop
            True

            ```
    """

    kind: ClassVar[str]
    _scope: ClassVar[Scope] = Scope.GLOBAL
    _registry: ClassVar[Registry[Operation]] = Registry("operation", plugins="pointclouds.operations")

    def __init_subclass__(cls, *, kind: str | None = None, scope: Scope | None = None, **kwargs: Any) -> None:
        """Record the scope a subclass declares, and register it under its kind.

        Args:
            kind: the name to store the operation under. Left out by the families and by a class that is not meant
                to be stored.
            scope: how much of a cloud the operation needs; inherited when left out.
            **kwargs: passed on to the next class in line.

        Raises:
            ValueError: when another class already holds `kind`.
        """
        super().__init_subclass__(**kwargs)
        if scope is not None:
            cls._scope = scope
        if kind is not None:
            Operation._registry.add(kind, cls)
            cls.kind = kind

    @property
    def label(self) -> str:
        """What to call the operation in a message: its kind, or its class when it has none."""
        return getattr(self, "kind", type(self).__name__)

    @property
    def scope(self) -> Scope:
        """How much of a cloud this operation needs to see to decide one point."""
        return self._scope

    @property
    def halo(self) -> float:
        """How far, in CRS units, a point's result may depend on other points when the scope is `LOCAL`."""
        return 0.0

    @property
    def moves(self) -> bool:
        """Whether the points come out somewhere else, or in other units, than they went in.

        A distance or a grid that was measured before such an operation does not fit the points after it.
        """
        return False

    @abstractmethod
    def apply(self, records: PointRecords) -> PointRecords:
        """Run the operation.

        Args:
            records: the points to work on; never modified.

        Returns:
            A new table.

        Examples:
            - The input is left as it is:
                ```python
                >>> import numpy as np
                >>> from pointclouds.ops.clip import InBBox
                >>> records = PointRecords(np.arange(3.0), np.zeros(3), np.zeros(3))
                >>> kept = InBBox((1, -1, 9, 1)).apply(records)
                >>> len(kept), len(records)
                (2, 3)

                ```
        """

    def to_spec(self) -> dict[str, Any]:
        """Write the operation down as plain values.

        Returns:
            A dict of `type` (the kind) and every parameter, holding only what JSON can: a box becomes a list, a
            CRS its authority code or WKT, an operation its own spec, and a number that is not finite the string
            `"inf"`, `"-inf"` or `"nan"`.

        Raises:
            TypeError: when the class has no kind of its own, or a parameter holds data (an array, a cloud, a
                function) that has no place in a spec.

        Examples:
            - A combination holds the specs of its parts:
                ```python
                >>> from pointclouds.ops.filter import AttributeIn
                >>> (~AttributeIn("classification", 7)).to_spec()
                {'type': 'not', 'selector': {'type': 'filter.in', 'name': 'classification', 'values': [7]}}

                ```
        """
        cls = type(self)
        if self._registry.find(getattr(cls, "kind", "")) is not cls:
            raise TypeError(f"{cls.__name__} has no kind of its own, so it cannot be written as a spec")
        spec: dict[str, Any] = {"type": self.kind}
        for field in fields(self):  # type: ignore[arg-type]  # every concrete operation is a dataclass
            spec[field.name] = self._encode(field.name, getattr(self, field.name))
        return spec

    @classmethod
    def from_spec(cls, spec: Mapping[str, Any]) -> Operation:
        """Build the operation a spec describes.

        Args:
            spec: what :meth:`to_spec` returned, or the same after a trip through JSON. A parameter that has a
                default may be left out.

        Returns:
            The operation; equal to the one the spec was written from.

        Raises:
            ValueError: when the spec has no `type`, names an operation that is not known or is not of the family
                this is called on, gives parameters the operation does not take or leaves out one it needs, or gives one
                of the wrong kind.

        Examples:
            - A family builds only its own members:
                ```python
                >>> Selector.from_spec({"type": "sample.voxel", "size": 0.5})
                VoxelSample(size=0.5)
                >>> Transform.from_spec({"type": "sample.voxel", "size": 0.5})
                Traceback (most recent call last):
                    ...
                ValueError: 'sample.voxel' is not a Transform

                ```
        """
        parameters = dict(spec)
        kind = parameters.pop("type", None)
        if kind is None:
            raise ValueError(f'an operation spec needs a "type"; got {dict(spec)!r}')
        target = Operation._registry.find(kind) if isinstance(kind, str) else None
        if target is None:
            raise ValueError(f"unknown operation {kind!r}; known are {sorted(Operation._registry)}")
        if not issubclass(target, cls):
            raise ValueError(f"{kind!r} is not a {cls.__name__}")
        known = {field.name: field for field in fields(target)}  # type: ignore[arg-type]
        if unknown := sorted(set(parameters) - set(known)):
            raise ValueError(f"{kind} takes no parameter(s) {unknown}; it takes {sorted(known)}")
        needed = [n for n, f in known.items() if f.default is MISSING and f.default_factory is MISSING]
        if missing := [name for name in needed if name not in parameters]:
            raise ValueError(f"{kind} needs parameter(s) {missing}")
        decoded = {name: Operation._decode(value) for name, value in parameters.items()}
        try:
            return target(**decoded)
        except TypeError as error:  # from code that was given, say, text for a number
            raise ValueError(f"{kind} cannot be built from {parameters}: {error}") from error

    def _encode(self, name: str, value: Any) -> Any:
        """Return a parameter as a value JSON can hold.

        Args:
            name: the parameter's name, for the message when it cannot be written.
            value: the parameter.

        Returns:
            The plain value.

        Raises:
            TypeError: when there is no plain form for it.
        """
        if isinstance(value, np.generic):
            value = value.item()
        if isinstance(value, float) and not math.isfinite(value):
            return repr(value)
        if value is None or isinstance(value, bool | int | float | str):
            return value
        if isinstance(value, Operation):
            return value.to_spec()
        if isinstance(value, CRS):
            return value.to_string()
        if isinstance(value, tuple | list | BBox):
            return [self._encode(name, item) for item in value]
        raise TypeError(f"{self.label} cannot be written as a spec: parameter {name!r} is a {type(value).__name__}")

    @staticmethod
    def _decode(value: Any) -> Any:
        """Undo :meth:`_encode` as far as the value alone allows; each class normalises its own parameters."""
        if isinstance(value, Mapping):
            return Operation.from_spec(value)
        if isinstance(value, list | tuple):
            return tuple(Operation._decode(item) for item in value)
        return _NON_FINITE.get(value, value) if isinstance(value, str) else value


class Selector(Operation):
    """An operation that keeps some of the points and changes nothing about them.

    Selectors combine: `a & b` keeps the points both keep, `~a` those `a` does not.

    Examples:
        - Ground points inside a box, and everything else:
            ```python
            >>> import numpy as np
            >>> from pointclouds.ops.clip import InBBox
            >>> from pointclouds.ops.filter import AttributeIn
            >>> records = PointRecords(np.arange(4.0), np.zeros(4), np.zeros(4), {"classification": [2, 2, 5, 2]})
            >>> wanted = AttributeIn("classification", 2) & InBBox((1, -1, 9, 1))
            >>> wanted.apply(records).x.tolist(), (~wanted).apply(records).x.tolist()
            ([1.0, 3.0], [0.0, 2.0])

            ```
    """

    @abstractmethod
    def select(self, records: PointRecords) -> np.ndarray:
        """Choose the points to keep.

        Args:
            records: the points to choose from.

        Returns:
            Either an `(N,)` boolean mask or an array of indices into the points, in the order to keep them.

        Examples:
            - A filter answers with a mask:
                ```python
                >>> import numpy as np
                >>> from pointclouds.ops.filter import AttributeRange
                >>> records = PointRecords(np.zeros(3), np.zeros(3), np.array([1.0, 5.0, 9.0]))
                >>> AttributeRange("z", 2, 6).select(records).tolist()
                [False, True, False]

                ```
        """

    def mask(self, records: PointRecords) -> np.ndarray:
        """Return the selection as a mask, whichever form :meth:`select` answers in.

        Args:
            records: the points to choose from.

        Returns:
            `(N,)` boolean array, `True` for a point that is kept.

        Examples:
            - A sampler answers with indices; this spreads them over the points:
                ```python
                >>> import numpy as np
                >>> from pointclouds.ops.decimate import VoxelSample
                >>> records = PointRecords(np.array([0.0, 0.5, 1.0]), np.zeros(3), np.zeros(3))
                >>> VoxelSample(1.0).select(records).tolist(), VoxelSample(1.0).mask(records).tolist()
                ([0, 2], [True, False, True])

                ```
        """
        chosen = self.select(records)
        if chosen.dtype == bool:
            return chosen
        mask = np.zeros(len(records), dtype=bool)
        mask[chosen] = True
        return mask

    def apply(self, records: PointRecords) -> PointRecords:
        """Return a table of the selected points, every column subset in step.

        Args:
            records: the points to work on; never modified.

        Returns:
            The new table.

        Examples:
            - Attributes are subset with the coordinates:
                ```python
                >>> import numpy as np
                >>> from pointclouds.ops.filter import AttributeRange
                >>> records = PointRecords(np.zeros(2), np.zeros(2), np.array([1.0, 5.0]), {"intensity": [10, 50]})
                >>> AttributeRange("z", 2, 6).apply(records).column("intensity").tolist()
                [50]

                ```
        """
        return records.take(self.select(records))

    def __and__(self, other: Selector) -> AllOf:
        """Keep the points both selectors keep."""
        return AllOf((*AllOf._parts_of(self), *AllOf._parts_of(other)))

    def __invert__(self) -> Selector:
        """Keep the points this selector does not."""
        return Not(self)


class Annotator(Operation):
    """An operation that adds columns, or replaces them, and keeps every point.

    A subclass answers :meth:`compute`; attaching the result to the table is done here.
    """

    @abstractmethod
    def compute(self, records: PointRecords) -> Mapping[str, np.ndarray]:
        """Work out the new columns.

        Args:
            records: the points to describe.

        Returns:
            Column name to array, each with one row per point.

        Examples:
            - The columns alone, without the table:
                ```python
                >>> import numpy as np
                >>> from pointclouds.classify.clusters import ConnectedComponents
                >>> records = PointRecords(np.array([0.0, 1.0, 9.0]), np.zeros(3), np.zeros(3))
                >>> {name: column.tolist() for name, column in ConnectedComponents(2.0).compute(records).items()}
                {'cluster_id': [0, 0, 1]}

                ```
        """

    def apply(self, records: PointRecords) -> PointRecords:
        """Return the table with the computed columns attached.

        Args:
            records: the points to work on; never modified.

        Returns:
            The new table.

        Examples:
            - Every point is still there, with a column more:
                ```python
                >>> import numpy as np
                >>> from pointclouds.classify.clusters import ConnectedComponents
                >>> records = PointRecords(np.array([0.0, 1.0, 9.0]), np.zeros(3), np.zeros(3))
                >>> ConnectedComponents(2.0).apply(records).names
                ('x', 'y', 'z', 'cluster_id')

                ```
        """
        return records.with_columns(**self.compute(records))


class Transform(Operation):
    """An operation that changes the coordinates, and possibly the CRS, of the points.

    It may drop a point it cannot place, but never adds one.
    """

    @property
    def moves(self) -> bool:
        """Always `True`."""
        return True


class Resampler(Operation):
    """An operation whose points are new ones, computed from the input and not taken from it."""


@dataclass(frozen=True)
class AllOf(Selector, kind="all_of"):
    """Keeps the points that every one of several selectors keeps.

    Usually written `a & b`. Each part looks at the whole input: `a & b` is not `b` applied to what `a` kept, which
    matters for a part that samples.

    Attributes:
        parts: the selectors, in order. With none, every point is kept.

    Examples:
        - Two conditions at once:
            ```python
            >>> import numpy as np
            >>> from pointclouds.ops.clip import InBBox
            >>> records = PointRecords(np.arange(5.0), np.zeros(5), np.zeros(5))
            >>> both = AllOf((InBBox((0, 0, 3, 1)), InBBox((2, 0, 9, 1))))
            >>> both.apply(records).x.tolist()
            [2.0, 3.0]

            ```
    """

    parts: tuple[Selector, ...] = ()

    def __post_init__(self) -> None:
        """Hold the parts as a tuple.

        Raises:
            TypeError: when a part is not a selector.
        """
        object.__setattr__(self, "parts", tuple(self.parts))
        if strangers := [part for part in self.parts if not isinstance(part, Selector)]:
            raise TypeError(f"only selectors can be combined; got {strangers!r}")

    @staticmethod
    def _parts_of(selector: Selector) -> tuple[Selector, ...]:
        """Return the parts of a combination, or the selector on its own, so that `a & b & c` stays flat."""
        return selector.parts if isinstance(selector, AllOf) else (selector,)

    @property
    def scope(self) -> Scope:
        """The widest scope among the parts."""
        return Scope.widest(part.scope for part in self.parts)

    @property
    def halo(self) -> float:
        """The largest halo among the parts."""
        return max((part.halo for part in self.parts), default=0.0)

    def select(self, records: PointRecords) -> np.ndarray:
        """Return the mask of points every part keeps.

        Args:
            records: the points to choose from.

        Returns:
            `(N,)` boolean mask of the points to keep.
        """
        mask = np.ones(len(records), dtype=bool)
        for part in self.parts:
            mask &= part.mask(records)
        return mask


@dataclass(frozen=True)
class Not(Selector, kind="not"):
    """Keeps the points another selector does not. Usually written `~selector`.

    Attributes:
        selector: the selection to turn around.

    Examples:
        - Drop the noise points:
            ```python
            >>> import numpy as np
            >>> from pointclouds.ops.filter import AttributeIn
            >>> records = PointRecords(np.arange(3.0), np.zeros(3), np.zeros(3), {"classification": [2, 7, 5]})
            >>> Not(AttributeIn("classification", 7)).apply(records).x.tolist()
            [0.0, 2.0]

            ```
    """

    selector: Selector

    def __post_init__(self) -> None:
        """Check what is negated.

        Raises:
            TypeError: when `selector` is not a selector.
        """
        if not isinstance(self.selector, Selector):
            raise TypeError(f"Not needs a selector; got {self.selector!r}")

    @property
    def scope(self) -> Scope:
        """The scope of the selection turned around."""
        return self.selector.scope

    @property
    def halo(self) -> float:
        """The halo of the selection turned around."""
        return self.selector.halo

    def select(self, records: PointRecords) -> np.ndarray:
        """Return the mask of points the selector leaves out.

        Args:
            records: the points to choose from.

        Returns:
            `(N,)` boolean mask of the points to keep.
        """
        return ~self.selector.mask(records)

    def __invert__(self) -> Selector:
        """Return the original selector: negating twice changes nothing."""
        return self.selector
