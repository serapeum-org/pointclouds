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
    from pointclouds.geometry import Mesh, Surface
    from pointclouds.ops.aggregate import Aggregator
    from pointclouds.points import PointCloud

__all__ = [
    "boundary_to_feature_collection",
    "mesh_to_dataset",
    "require_pyramids",
    "surface_to_dataset",
    "to_dataset",
    "to_feature_collection",
]

_GIS_HINT = "This needs the optional GIS stack (pyramids-gis). Install it with: pip install pointclouds[gis]"


def _require(module: str, *names: str) -> tuple[Any, ...]:
    """Import `names` from a pyramids submodule lazily, or raise the `[gis]` hint.

    This is the single chokepoint for every pyramids import in the package. It uses the `__import__`
    builtin (not :func:`importlib.import_module`) so a test that blocks the import by monkeypatching
    `builtins.__import__` still exercises the hint path.

    Args:
        module: the dotted pyramids submodule to import, e.g. `"pyramids.dataset"`.
        names: the attribute names to pull from it.

    Returns:
        The requested attributes, in the order given.

    Raises:
        MissingExtraError: when pyramids is not installed, with a message that names
            `pip install pointclouds[gis]` rather than surfacing the bare import error.
    """
    try:
        imported = __import__(module, fromlist=list(names))
    except ModuleNotFoundError as exc:  # pragma: no cover - environment-specific
        raise MissingExtraError(_GIS_HINT) from exc
    return tuple(getattr(imported, name) for name in names)


def require_pyramids() -> tuple[Any, Any]:
    """Return `(Dataset, GeoReference)` from pyramids, or raise a hint naming the extra.

    Returns:
        The `pyramids.dataset.Dataset` and `GeoReference` classes.

    Raises:
        MissingExtraError: when pyramids is not installed, with a message that names
            `pip install pointclouds[gis]` rather than surfacing the bare import error.

    Examples:
        - The two classes a gridded result is wrapped with (needs the `[gis]` extra):
            ```python
            >>> dataset_cls, geo_reference_cls = require_pyramids()  # doctest: +SKIP
            >>> dataset_cls.__name__, geo_reference_cls.__name__  # doctest: +SKIP
            ('Dataset', 'GeoReference')

            ```
    """
    dataset, geo_reference = _require("pyramids.dataset", "Dataset", "GeoReference")
    return dataset, geo_reference


def to_dataset(
    cloud: PointCloud,
    *,
    cell_size: float,
    dimension: str = "z",
    aggregate: str | Aggregator = "mean",
    mode: str = "bin",
    radius: float | None = None,
    bounds: tuple[float, float, float, float] | None = None,
    nodata: float = np.nan,
    rbf_kernel: str = "thin_plate_spline",
    rbf_smoothing: float = 0.0,
) -> Any:
    """Grid `cloud` with :func:`pointclouds.ops.grid.to_grid` and wrap the result as a pyramids `Dataset`.

    This is the `[gis]`-extra bridge from a point cloud to a raster surface: it does no binning of its own,
    delegating every gridding option to `to_grid` (so the aggregate vocabulary is identical -
    `min`/`max`/`mean`/`count`/`stdev`/`median`/`idw`/`p<n>` and the interpolators
    `nn`/`tin`/`rbf`), and turns the resulting `(array, transform, crs)` into a single-band `Dataset`
    whose GDAL transform, EPSG and nodata match.

    Args:
        cloud: the point cloud to grid.
        cell_size: the pixel edge length in CRS units; must be positive.
        dimension: the column to grid; `"z"` unless stated.
        aggregate: how each cell's value is formed. A block/window reduction of the z-values in (or near) a
            cell - `min`, `max`, `mean`, `count`, `stdev`, `median`, `idw`, or a percentile
            `p<n>` such as `p95` - or a spatial interpolation sampled at each cell centre: `nn`, `tin`
            or `rbf`.
        mode: `"bin"` (points inside the pixel) or `"radius"` (points within `radius` of its centre).
            The interpolators ignore it.
        radius: the search radius for `mode="radius"`; defaults to `cell_size * sqrt(2)` when `None`.
        bounds: `(xmin, ymin, xmax, ymax)` extent to grid; defaults to the cloud's own bounds.
        nodata: the value written to empty cells and recorded as the `Dataset`'s no-data value; the
            default `NaN` forces a float grid. `aggregate="count"` is the exception - an empty cell
            counts `0`, not `nodata`, so the recorded no-data value does not apply to a count grid.
        rbf_kernel: the kernel for `aggregate="rbf"` (`"thin_plate_spline"`, `"linear"`, `"cubic"` or
            `"quintic"`); ignored otherwise.
        rbf_smoothing: the smoothing parameter for the rbf kernel; `0.0` interpolates exactly. Ignored unless
            `aggregate="rbf"`.

    Returns:
        A `pyramids.dataset.Dataset` wrapping the gridded surface.

    Raises:
        MissingExtraError: when pyramids is not installed (names the `[gis]` extra).
        ValueError: propagated from `to_grid` for a non-positive `cell_size`, an empty extent, an unknown
            `mode`, a `radius` that is not positive with `mode="radius"`, or an unrecognised `aggregate`.

    Examples:
        - Grid to a 2 x 2 raster (needs the `[gis]` extra):
            ```python
            >>> import numpy as np
            >>> from pointclouds import PointCloud
            >>> cloud = PointCloud(x=np.array([0.0, 2, 2, 0]), y=np.array([0.0, 0, 2, 2]), z=np.arange(4.0), crs=28992)
            >>> dataset = to_dataset(cloud, cell_size=1.0, aggregate="max")  # doctest: +SKIP
            >>> dataset.epsg, dataset.shape  # doctest: +SKIP
            (28992, (1, 2, 2))

            ```
    """
    require_pyramids()  # fail on a missing extra before paying for the gridding
    surface = cloud.to_grid(
        cell_size=cell_size,
        dimension=dimension,
        aggregate=aggregate,
        mode=mode,
        radius=radius,
        bounds=bounds,
        nodata=nodata,
        rbf_kernel=rbf_kernel,
        rbf_smoothing=rbf_smoothing,
    )
    return surface_to_dataset(surface, nodata=nodata)


def surface_to_dataset(surface: Surface | tuple[np.ndarray, Any, Any], *, nodata: float = np.nan) -> Any:
    """Wrap a gridded surface as a single-band pyramids `Dataset`.

    Use this when the grid already exists - the result of
    :meth:`~pointclouds.points.PointCloud.to_grid`, or of work done on it since - and only the hand-off to
    pyramids is left. :func:`to_dataset` is the same step with the gridding in front of it.

    Args:
        surface: a :class:`~pointclouds.geometry.Surface`, or any `(array, transform, crs)` triple: the
            `(rows, cols)` grid, its GDAL-style affine 6-tuple, and a :class:`pyproj.CRS` or `None`.
        nodata: the value to record as the `Dataset`'s no-data value. It should be the value the grid's empty
            cells hold - the `nodata` passed to `to_grid`.

    Returns:
        A `pyramids.dataset.Dataset` holding the array, with the surface's geotransform and the EPSG code of its
        CRS (no EPSG when the CRS is `None`).

    Raises:
        MissingExtraError: when pyramids is not installed (names the `[gis]` extra).

    Examples:
        - Wrap a surface that has already been gridded (needs the `[gis]` extra):
            ```python
            >>> import numpy as np
            >>> from pointclouds import PointCloud
            >>> cloud = PointCloud(x=np.array([0.0, 2, 2, 0]), y=np.array([0.0, 0, 2, 2]), z=np.arange(4.0), crs=28992)
            >>> surface = cloud.to_grid(cell_size=1.0, aggregate="max", nodata=-9999.0)
            >>> dataset = surface_to_dataset(surface, nodata=-9999.0)  # doctest: +SKIP
            >>> float(dataset.no_data_value[0]), dataset.epsg  # doctest: +SKIP
            (-9999.0, 28992)

            ```
    """
    dataset_cls, geo_reference_cls = require_pyramids()
    array, transform, crs = surface
    epsg = None if crs is None else crs.to_epsg()
    dataset = dataset_cls.from_array(array, geo_ref=geo_reference_cls(geo=transform, epsg=epsg), no_data_value=nodata)
    if crs is not None and epsg is None:
        dataset.crs = crs.to_wkt()  # `GeoReference` takes a code only, and not every CRS has one
    return dataset


def mesh_to_dataset(mesh: Mesh) -> Any:
    """Wrap a TIN as a pyramids `MeshDataset`, with the height as a node variable.

    Args:
        mesh: what :meth:`~pointclouds.points.PointCloud.to_mesh` returns, or any `(vertices, faces, crs)`
            triple: `(V, 3)` coordinates, `(F, 3)` vertex indices, and a :class:`pyproj.CRS` with an EPSG code.

    Returns:
        A `pyramids.netcdf.ugrid.MeshDataset` with one node per vertex, one face per triangle, and a node
        variable named `z`.

    Raises:
        MissingExtraError: when pyramids is not installed (names the `[gis]` extra).
        ValueError: when the mesh has no CRS, or one without an EPSG code. A `MeshDataset` records its CRS as a
            code and assumes EPSG:4326 when given none, so such a mesh would come out in the wrong place.

    Examples:
        - Triangulate and hand over (needs the `[gis]` extra):
            ```python
            >>> import numpy as np
            >>> from pointclouds import PointCloud
            >>> cloud = PointCloud(x=np.array([0.0, 2, 2, 0]), y=np.array([0.0, 0, 2, 2]), z=np.arange(4.0), crs=28992)
            >>> dataset = mesh_to_dataset(cloud.to_mesh())  # doctest: +SKIP
            >>> dataset.n_node, dataset.n_face, dataset.epsg  # doctest: +SKIP
            (4, 2, 28992)

            ```
    """
    (mesh_dataset_cls,) = _require("pyramids.netcdf.ugrid", "MeshDataset")
    vertices, faces, crs = mesh
    if crs is None:
        raise ValueError("the mesh has no CRS, which a MeshDataset needs; build the cloud with crs=... first")
    epsg = crs.to_epsg()
    if epsg is None:
        raise ValueError(
            f"the mesh's CRS has no EPSG code, which is the only way a MeshDataset records one: {crs.to_string()!r}; "
            "reproject the cloud with to_crs() to a CRS that has a code first"
        )
    return mesh_dataset_cls.from_arrays(
        node_x=vertices[:, 0],
        node_y=vertices[:, 1],
        face_node_connectivity=faces,
        data={"z": vertices[:, 2]},
        data_locations={"z": "node"},
        epsg=epsg,
    )


def boundary_to_feature_collection(cloud: PointCloud, *, max_edge: float | None = None) -> Any:
    """Outline a cloud as a one-polygon pyramids `FeatureCollection`.

    Args:
        cloud: the cloud to outline; filter it first to outline one class.
        max_edge: see :meth:`~pointclouds.points.PointCloud.boundary`.

    Returns:
        A `pyramids.feature.FeatureCollection` holding a single polygon in the cloud's CRS.

    Raises:
        MissingExtraError: when pyramids is not installed (names the `[gis]` extra).
        ValueError: when the cloud has no outline to trace (see :meth:`~pointclouds.points.PointCloud.boundary`).

    Examples:
        - The outline of a 2 x 2 square (needs the `[gis]` extra):
            ```python
            >>> import numpy as np
            >>> from pointclouds import PointCloud
            >>> cloud = PointCloud(x=np.array([0.0, 2, 2, 0]), y=np.array([0.0, 0, 2, 2]), z=np.arange(4.0), crs=28992)
            >>> outline = boundary_to_feature_collection(cloud)  # doctest: +SKIP
            >>> len(outline), float(outline.geometry.iloc[0].area)  # doctest: +SKIP
            (1, 4.0)

            ```
    """
    (feature_collection_cls,) = _require("pyramids.feature", "FeatureCollection")
    (polygon_cls,) = _require("shapely.geometry", "Polygon")
    ring = cloud.boundary(max_edge=max_edge)
    return feature_collection_cls(geometry=[polygon_cls(ring)], crs=cloud.crs)


def to_feature_collection(cloud: PointCloud, *, dimensions: tuple[str, ...] = ()) -> Any:
    """Build a point `FeatureCollection` from the cloud's xyz and a chosen set of attribute columns.

    Each point becomes a 2-D `POINT` feature at the cloud's `(x, y)` in the cloud's CRS, with `z` carried
    as a column (not as a geometry Z coordinate). Every name in `dimensions` is attached as a further column,
    taking the cloud's own array for that dimension - dtype preserved - so a (typically decimated) cloud can be
    handed to pyramids' vector stack with exactly the attributes a caller needs and no more.

    Args:
        cloud: the point cloud to convert; its records are loaded if they are not in memory yet.
        dimensions: the attribute names to attach as columns, besides the always-present `z` - e.g.
            `("intensity", "classification")`. `x`, `y` and `z` are also accepted here. The default
            empty tuple attaches nothing beyond `z`.

    Returns:
        A `pyramids.feature.FeatureCollection` of one point per cloud point, in the cloud's CRS.

    Raises:
        MissingExtraError: when pyramids is not installed (names the `[gis]` extra).
        MissingDimensionError: when a name in `dimensions` is neither `x`/`y`/`z` nor a dimension the cloud
            actually carries.

    Examples:
        - One point feature per point (needs the `[gis]` extra):
            ```python
            >>> import numpy as np
            >>> from pointclouds import PointCloud
            >>> cloud = PointCloud(x=np.array([0.0, 2, 2, 0]), y=np.array([0.0, 0, 2, 2]), z=np.arange(4.0), crs=28992)
            >>> points = to_feature_collection(cloud)  # doctest: +SKIP
            >>> len(points), points["z"].tolist()  # doctest: +SKIP
            (4, [0.0, 1.0, 2.0, 3.0])

            ```
    """
    (feature_collection_cls,) = _require("pyramids.feature", "FeatureCollection")
    records = cloud.records
    collection = feature_collection_cls.from_xyz(records.x, records.y, records.z, crs=records.crs)

    for name in dimensions:
        if name not in records:
            raise MissingDimensionError(f"cloud does not carry dimension {name!r}; it has {sorted(records.names)}")
        collection[name] = records.column(name)
    return collection
