"""pointclouds - point cloud (LAS/LAZ/COPC/EPT) I/O, filtering, decimation and gridding.

The public entry point is :class:`~pointclouds.points.PointCloud`, and :class:`~pointclouds.catalog.Catalog` for many
files. The GIS converters in :mod:`pointclouds.convert` require the optional `[gis]` extra; importing the package needs
the core dependency set only (numpy / laspy / pyproj / scipy) and never GDAL.
"""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as _version

from pointclouds.catalog import Catalog
from pointclouds.classify import TreeTops, classify_ground, detect_trees
from pointclouds.errors import PointCloudError
from pointclouds.geometry import BBox, GridGeometry, Mesh, Surface
from pointclouds.ops.pipeline import Pipeline
from pointclouds.points import PointCloud

try:
    __version__ = _version("pointclouds")
except PackageNotFoundError:  # pragma: no cover
    __version__ = "unknown"

__all__ = [
    "BBox",
    "Catalog",
    "GridGeometry",
    "Mesh",
    "Pipeline",
    "PointCloud",
    "PointCloudError",
    "Surface",
    "TreeTops",
    "__version__",
    "classify_ground",
    "detect_trees",
]
