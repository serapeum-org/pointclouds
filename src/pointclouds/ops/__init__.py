"""Operations on a point cloud, each an object: select, transform, triangulate, grid.

Importing this package registers every operation it holds, so a stored one can be rebuilt by name.
"""

from __future__ import annotations

from pointclouds.ops import affine, clip, decimate, filter, grid, pipeline, reproject  # noqa: A004 - what it does

__all__ = ["affine", "clip", "decimate", "filter", "grid", "pipeline", "reproject"]
