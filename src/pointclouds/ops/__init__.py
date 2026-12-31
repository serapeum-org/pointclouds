"""Operations on a point cloud, each an object: select, transform, triangulate, grid.

Importing this package registers every operation it holds, so a stored one can be rebuilt by name.
"""

from __future__ import annotations

from pointclouds.ops import (  # noqa: A004 - a module is named after what it does
    affine,
    clip,
    decimate,
    filter,
    grid,
    outliers,
    pipeline,
    reproject,
)

__all__ = ["affine", "clip", "decimate", "filter", "grid", "outliers", "pipeline", "reproject"]
