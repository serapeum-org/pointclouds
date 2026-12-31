"""The pyramids boundary: importing pyramids happens here and nowhere else.

This is the ONLY module in the package permitted to import ``pyramids``, and it does so lazily inside
:func:`require_pyramids` behind a guarded import. Importing this module with the core dependency set alone must
succeed; only *calling into* the GIS stack requires the ``[gis]`` extra.

The converters build on the core ``ops.grid.to_grid``: :func:`to_dataset` grids a cloud to a pyramids
``Dataset``, and :func:`to_feature_collection` turns a (typically decimated) cloud into a point
``FeatureCollection``. Each calls into the GIS stack only when invoked, so importing this module - and the
package - with the core dependency set alone still succeeds.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from pointclouds.errors import MissingDimensionError, MissingExtraError

if TYPE_CHECKING:
    from pointclouds.points import PointCloud

__all__ = ["require_pyramids", "to_dataset", "to_feature_collection"]

_GIS_HINT = "This needs the optional GIS stack (pyramids-gis). Install it with: pip install pointclouds[gis]"


def _require(module: str, *names: str) -> tuple[Any, ...]:
    """Import ``names`` from a pyramids submodule lazily, or raise the ``[gis]`` hint.

    This is the single chokepoint for every pyramids import in the package. It uses the ``__import__``
    builtin (not :func:`importlib.import_module`) so a test that blocks the import by monkeypatching
    ``builtins.__import__`` still exercises the hint path.

    Args:
        module: the dotted pyramids submodule to import, e.g. ``"pyramids.dataset"``.
        names: the attribute names to pull from it.

    Returns:
        The requested attributes, in the order given.

    Raises:
        ModuleNotFoundError: when pyramids is not installed, with a message that names
            ``pip install pointclouds[gis]`` rather than surfacing the bare import error.
    """
    try:
        imported = __import__(module, fromlist=list(names))
    except ModuleNotFoundError as exc:  # pragma: no cover - environment-specific
        raise MissingExtraError(_GIS_HINT) from exc
    return tuple(getattr(imported, name) for name in names)


def require_pyramids() -> tuple[Any, Any]:
    """Return ``(Dataset, GeoReference)`` from pyramids, or raise a hint naming the extra.

    Returns:
        The ``pyramids.dataset.Dataset`` and ``GeoReference`` classes.

    Raises:
        ModuleNotFoundError: when pyramids is not installed, with a message that names
            ``pip install pointclouds[gis]`` rather than surfacing the bare import error.
    """
    dataset, geo_reference = _require("pyramids.dataset", "Dataset", "GeoReference")
    return dataset, geo_reference


def to_dataset(
    cloud: PointCloud,
    *,
    cell_size: float,
    aggregate: str = "mean",
    mode: str = "bin",
    radius: float | None = None,
    bounds: tuple[float, float, float, float] | None = None,
    nodata: float = np.nan,
    rbf_kernel: str = "thin_plate_spline",
    rbf_smoothing: float = 0.0,
) -> Any:
    """Grid ``cloud`` with :func:`pointclouds.ops.grid.to_grid` and wrap the result as a pyramids ``Dataset``.

    This is the ``[gis]``-extra bridge from a point cloud to a raster surface: it does no binning of its own,
    delegating every gridding option to ``to_grid`` (so the aggregate vocabulary is identical -
    ``min``/``max``/``mean``/``count``/``stdev``/``median``/``idw``/``p<n>`` and the interpolators
    ``nn``/``tin``/``rbf``), and turns the resulting ``(array, transform, crs)`` into a single-band ``Dataset``
    whose GDAL transform, EPSG and nodata match.

    Args:
        cloud: the point cloud to grid.
        cell_size: the pixel edge length in CRS units; must be positive.
        aggregate: how each cell's value is formed. A block/window reduction of the z-values in (or near) a
            cell - ``min``, ``max``, ``mean``, ``count``, ``stdev``, ``median``, ``idw``, or a percentile
            ``p<n>`` such as ``p95`` - or a spatial interpolation sampled at each cell centre: ``nn``, ``tin``
            or ``rbf``.
        mode: ``"bin"`` (points inside the pixel) or ``"radius"`` (points within ``radius`` of its centre).
            The interpolators ignore it.
        radius: the search radius for ``mode="radius"``; defaults to ``cell_size * sqrt(2)`` when ``None``.
        bounds: ``(xmin, ymin, xmax, ymax)`` extent to grid; defaults to the cloud's own bounds.
        nodata: the value written to empty cells and recorded as the ``Dataset``'s no-data value; the
            default ``NaN`` forces a float grid. ``aggregate="count"`` is the exception - an empty cell
            counts ``0``, not ``nodata``, so the recorded no-data value does not apply to a count grid.
        rbf_kernel: the kernel for ``aggregate="rbf"`` (``"thin_plate_spline"``, ``"linear"``, ``"cubic"`` or
            ``"quintic"``); ignored otherwise.
        rbf_smoothing: the smoothing parameter for the rbf kernel; ``0.0`` interpolates exactly. Ignored unless
            ``aggregate="rbf"``.

    Returns:
        A ``pyramids.dataset.Dataset`` wrapping the gridded surface.

    Raises:
        ModuleNotFoundError: when pyramids is not installed (names the ``[gis]`` extra).
        ValueError: propagated from ``to_grid`` for a non-positive ``cell_size``, an empty extent, an unknown
            ``mode`` or an unrecognised ``aggregate``.
    """
    from pointclouds.ops.grid import to_grid

    dataset_cls, geo_reference_cls = require_pyramids()
    array, transform, crs = to_grid(
        cloud,
        cell_size=cell_size,
        aggregate=aggregate,
        mode=mode,
        radius=radius,
        bounds=bounds,
        nodata=nodata,
        rbf_kernel=rbf_kernel,
        rbf_smoothing=rbf_smoothing,
    )
    geo_ref = geo_reference_cls(geo=transform, epsg=None if crs is None else crs.to_epsg())
    return dataset_cls.from_array(array, geo_ref=geo_ref, no_data_value=nodata)


def to_feature_collection(cloud: PointCloud, *, dimensions: tuple[str, ...] = ()) -> Any:
    """Build a point ``FeatureCollection`` from the cloud's xyz and a chosen set of attribute columns.

    Each point becomes a 2-D ``POINT`` feature at the cloud's ``(x, y)`` in the cloud's CRS, with ``z`` carried
    as a column (not as a geometry Z coordinate). Every name in ``dimensions`` is attached as a further column,
    taking the cloud's own array for that dimension - dtype preserved - so a (typically decimated) cloud can be
    handed to pyramids' vector stack with exactly the attributes a caller needs and no more.

    Args:
        cloud: the point cloud to convert; its records are loaded if they are not in memory yet.
        dimensions: the attribute names to attach as columns, besides the always-present ``z`` - e.g.
            ``("intensity", "classification")``. ``x``, ``y`` and ``z`` are also accepted here. The default
            empty tuple attaches nothing beyond ``z``.

    Returns:
        A ``pyramids.feature.FeatureCollection`` of one point per cloud point, in the cloud's CRS.

    Raises:
        ModuleNotFoundError: when pyramids is not installed (names the ``[gis]`` extra).
        ValueError: when a name in ``dimensions`` is neither ``x``/``y``/``z`` nor a dimension the cloud
            actually carries.
    """
    (feature_collection_cls,) = _require("pyramids.feature", "FeatureCollection")
    cloud = cloud.load()
    collection = feature_collection_cls.from_xyz(cloud.x, cloud.y, cloud.z, crs=cloud.crs)

    lookup = {"x": cloud.x, "y": cloud.y, "z": cloud.z, **cloud.attributes}
    for name in dimensions:
        key = name.lower()
        if key not in lookup:
            raise MissingDimensionError(f"cloud does not carry dimension {name!r}; it has {sorted(lookup)}")
        collection[name] = lookup[key]
    return collection
