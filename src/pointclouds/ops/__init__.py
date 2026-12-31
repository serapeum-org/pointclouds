"""Operations on a point cloud, each an object: select, transform, triangulate, grid.

Importing this package registers every operation it holds, so a stored one can be rebuilt by name.
"""

from __future__ import annotations

from pointclouds.ops import clip, decimate, filter, grid  # noqa: A004 - the module is named after what it does

__all__ = ["clip", "decimate", "filter", "grid"]
