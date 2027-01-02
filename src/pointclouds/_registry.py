"""Classes found by name, whoever wrote them."""

from __future__ import annotations

from collections.abc import Iterator
from importlib.metadata import entry_points
from typing import Generic, TypeVar

__all__ = ["Registry"]

T = TypeVar("T")


class Registry(Generic[T]):
    """The classes of one kind, each under the name it is asked for by.

    A base class holds one and adds every subclass that states a name. When the registry has a plugin group, a name it
    does not hold is looked for among the installed packages that advertise one in that entry-point group.

    Examples:
        - A name belongs to one class:
            ```python
            >>> shapes = Registry("shape")
            >>> shapes.add("circle", int)
            >>> shapes.find("circle"), sorted(shapes)
            (<class 'int'>, ['circle'])
            >>> shapes.add("circle", float)
            Traceback (most recent call last):
                ...
            ValueError: the shape name 'circle' is already taken by builtins.int

            ```
    """

    def __init__(self, what: str, *, plugins: str | None = None) -> None:
        """Start empty.

        Args:
            what: what the classes are, for messages, such as `"operation"`.
            plugins: the entry-point group other packages advertise theirs in, or `None` for none.
        """
        self._what = what
        self._plugins = plugins
        self._classes: dict[str, type[T]] = {}

    def __iter__(self) -> Iterator[str]:
        """Go through the names held so far."""
        return iter(self._classes)

    def add(self, name: str, cls: type[T]) -> None:
        """Put a class under a name.

        Args:
            name: the name.
            cls: the class. The same class defined again (a notebook cell run twice) replaces the earlier one.

        Raises:
            ValueError: when a different class already holds the name.
        """
        holder = self._classes.get(name)
        if holder is not None and (holder.__module__, holder.__qualname__) != (cls.__module__, cls.__qualname__):
            taken = f"{holder.__module__}.{holder.__qualname__}"
            raise ValueError(f"the {self._what} name {name!r} is already taken by {taken}")
        self._classes[name] = cls

    def find(self, name: str) -> type[T] | None:
        """Return the class under a name, loading the plugin that advertises it when need be.

        Args:
            name: the name to look up.

        Returns:
            The class, or `None` when neither this package nor an installed plugin has it.
        """
        if name not in self._classes and self._plugins is not None:
            for plugin in entry_points(group=self._plugins, name=name):
                plugin.load()  # importing the class adds it
        return self._classes.get(name)
