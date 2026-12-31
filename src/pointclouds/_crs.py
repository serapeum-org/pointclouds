"""CRS helpers shared by every layer of the package.

Private to the package. A point cloud's CRS is always a :class:`pyproj.CRS` (or `None` when no SRS is known), never
a GDAL or pyramids object - that is the dependency boundary the package exists to keep. Callers, though, hand a CRS
over in several spellings: a `CRS`, an authority string such as `"EPSG:28992"`, a WKT string, or a bare integer
EPSG code. :func:`as_crs` is the one place that turns any of them into a `CRS`, so every entry point accepts the
same inputs and stores the same type.
"""

from __future__ import annotations

from pyproj import CRS

__all__ = ["as_crs", "has_vertical_axis"]


def as_crs(value: CRS | str | int | None) -> CRS | None:
    """Coerce a CRS given in any accepted spelling to a :class:`pyproj.CRS`.

    Args:
        value: a :class:`pyproj.CRS`, anything :meth:`pyproj.CRS.from_user_input` accepts (an authority string
            such as `"EPSG:28992"`, a WKT or PROJ string, an integer EPSG code), or `None`.

    Returns:
        The `CRS`, or `None` when `value` is `None`. A `CRS` passed in is returned as is, not copied.

    Raises:
        pyproj.exceptions.CRSError: when `value` is not a CRS pyproj can interpret.

    Examples:
        - An authority string and the matching integer code give the same CRS:
            ```python
            >>> as_crs("EPSG:28992") == as_crs(28992)
            True
            >>> as_crs(28992).to_epsg()
            28992

            ```
        - `None` means "no known SRS" and passes through:
            ```python
            >>> as_crs(None) is None
            True

            ```
        - A `CRS` is returned unchanged:
            ```python
            >>> from pyproj import CRS
            >>> crs = CRS.from_epsg(4326)
            >>> as_crs(crs) is crs
            True

            ```
    """
    if value is None or isinstance(value, CRS):
        return value
    return CRS.from_user_input(value)


def has_vertical_axis(crs: CRS) -> bool:
    """Whether `crs` carries height, so a vertical datum shift is meaningful.

    True for a compound CRS (horizontal + vertical), a 3-D CRS (three axes), or a bare vertical CRS; false for a
    plain 2-D horizontal CRS, where there is no z to transform.

    Args:
        crs: the CRS to inspect.

    Returns:
        `True` when the CRS has a vertical component.

    Examples:
        - A projected 2-D CRS has no height axis; a compound one does:
            ```python
            >>> from pyproj import CRS
            >>> has_vertical_axis(CRS.from_epsg(28992))
            False
            >>> has_vertical_axis(CRS.from_epsg(7415))
            True

            ```
    """
    return crs.is_compound or crs.is_vertical or len(crs.axis_info) >= 3


def same_crs(a: CRS | None, b: CRS | None) -> bool:
    """Whether two CRSs are the same, counting `None` as equal only to `None`.

    Args:
        a: a CRS, or `None` for none known.
        b: the other.

    Returns:
        `True` when they are.

    Examples:
        - Not knowing is not the same as any CRS:
            ```python
            >>> rd = CRS.from_epsg(28992)
            >>> same_crs(rd, CRS.from_user_input("EPSG:28992")), same_crs(rd, None), same_crs(None, None)
            (True, False, True)

            ```
    """
    if a is None or b is None:
        return a is None and b is None
    return a == b
