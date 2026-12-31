"""The exceptions this package raises.

Every error the package raises on purpose derives from :class:`PointCloudError`, so a caller can catch the
package's failures with one `except` clause and let everything else propagate.

Each subclass **also** inherits the built-in exception the package raised before this hierarchy existed. An
unknown dimension is still a `KeyError`, a missing optional dependency is still a `ModuleNotFoundError`, and so
on - so code written against the built-in types keeps working unchanged:

- :class:`UnknownDimensionError` - a dimension name the package does not know. Also a `KeyError`.
- :class:`MissingDimensionError` - a known dimension the cloud at hand does not carry. Also a `ValueError`.
- :class:`UnsupportedFormatError` - a file or source that is not a format the package reads or writes. Also a
  `ValueError`.
- :class:`MissingExtraError` - an optional dependency behind an extra (`[gis]`, `[cloud]`) is not installed. Also
  a `ModuleNotFoundError`.

Argument errors that are not about dimensions, formats or extras (a non-positive cell size, an inverted bounding
box) stay plain `ValueError`: there is nothing package-specific to catch about them.

This module imports nothing from the rest of the package, so every other module may import it.
"""

from __future__ import annotations

__all__ = [
    "MissingDimensionError",
    "MissingExtraError",
    "PointCloudError",
    "UnknownDimensionError",
    "UnsupportedFormatError",
]


class PointCloudError(Exception):
    """Base class of every exception this package raises on purpose.

    Examples:
        - One clause catches any of the package's own errors, whatever built-in type each also is:
            ```python
            >>> import numpy as np
            >>> from pointclouds import PointCloud
            >>> from pointclouds.errors import PointCloudError
            >>> cloud = PointCloud(x=np.zeros(2), y=np.zeros(2), z=np.zeros(2))
            >>> try:
            ...     cloud.to_array(("X", "not_a_dimension"))
            ... except PointCloudError as error:
            ...     print("the package said:", error.args[0])
            the package said: unknown dimension 'not_a_dimension'; this cloud holds ['x', 'y', 'z']

            ```
    """


class UnknownDimensionError(PointCloudError, KeyError):
    """A dimension name the package does not know.

    Raised when a caller asks for a dimension that is neither a standard one nor one the cloud carries - most
    often a misspelling. It is also a `KeyError`, which is what the package raised here before.

    Examples:
        - It is caught as a `KeyError` by existing code:
            ```python
            >>> import numpy as np
            >>> from pointclouds import PointCloud
            >>> cloud = PointCloud(x=np.zeros(2), y=np.zeros(2), z=np.zeros(2))
            >>> try:
            ...     cloud.to_array(("X", "not_a_dimension"))
            ... except KeyError as error:
            ...     print(error.args[0])
            unknown dimension 'not_a_dimension'; this cloud holds ['x', 'y', 'z']

            ```
    """


class MissingDimensionError(PointCloudError, ValueError):
    """A known dimension the cloud at hand does not carry.

    Raised when an operation needs an attribute - to filter on it, stack it, or merge it - and this cloud has
    none of it. It is also a `ValueError`, which is what the package raised here before.

    Examples:
        - Filtering on an attribute the cloud was built without:
            ```python
            >>> import numpy as np
            >>> from pointclouds import PointCloud
            >>> cloud = PointCloud(x=np.zeros(2), y=np.zeros(2), z=np.zeros(2))
            >>> try:
            ...     cloud.filter(classification=2)
            ... except MissingDimensionError as error:
            ...     print(error)
            cannot filter on 'classification': this cloud carries no classification data

            ```
    """


class UnsupportedFormatError(PointCloudError, ValueError):
    """A file or source that is not a format the package reads or writes.

    Raised when a path's suffix, or a source's content, does not match a supported format. It is also a
    `ValueError`, which is what the package raised here before.

    Examples:
        - A suffix no reader claims:
            ```python
            >>> from pointclouds import PointCloud
            >>> try:
            ...     PointCloud.read_file("survey.xyz")
            ... except UnsupportedFormatError as error:
            ...     print(error)
            no format reads 'survey.xyz'; expected one of ['.copc.laz', '.las', '.laz', '.ply', '.splat']

            ```
    """


class MissingExtraError(PointCloudError, ModuleNotFoundError):
    """An optional dependency behind an extra is not installed.

    Raised by the guarded imports for the `[gis]` extra (pyramids) and the `[cloud]` extra (fsspec); the message
    names the `pip install pointclouds[...]` command that provides it. It is also a `ModuleNotFoundError`, which is
    what the package raised here before.

    Examples:
        - An `except ModuleNotFoundError` written before this class existed still catches it:
            ```python
            >>> try:
            ...     raise MissingExtraError("Install it with: pip install pointclouds[gis]")
            ... except ModuleNotFoundError as error:
            ...     print(error)
            Install it with: pip install pointclouds[gis]

            ```
    """
