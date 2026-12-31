"""Concatenate several clouds into one mapping of arrays.

The joining itself - settling the CRS, checking that every cloud carries the same attributes - is
:meth:`pointclouds.records.PointRecords.concatenate`, which :meth:`PointCloud.merge` calls directly.
:func:`merge_arrays` is the same operation for a caller that wants the plain arrays.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

from pointclouds.records import PointRecords

if TYPE_CHECKING:
    from pointclouds.points import PointCloud

__all__ = ["merge_arrays"]


def merge_arrays(clouds: Sequence[PointCloud]) -> dict[str, Any]:
    """Concatenate the clouds' arrays and resolve a single CRS.

    A zero-point cloud is a no-op participant: it contributes no rows and takes no part in resolving the CRS or
    in deciding which attributes are present, so it never turns a valid merge into a conflict.

    Args:
        clouds: the clouds to merge, in order; each is loaded if its records are not in memory yet.

    Returns:
        A mapping of ``PointCloud`` constructor keyword to value: ``x``/``y``/``z``, the ``crs``, and each
        attribute that every point-carrying cloud has. An attribute no cloud carries is omitted; the CRS is the
        one shared by the point-carrying clouds, or ``None`` when none carry points.

    Raises:
        ValueError: when ``clouds`` is empty, when the clouds disagree on CRS, or when an attribute is present
            on some clouds but absent on others (so the concatenation would misalign).

    Examples:
        >>> import numpy as np
        >>> from pointclouds import PointCloud
        >>> a = PointCloud(x=np.zeros(2), y=np.zeros(2), z=np.zeros(2))
        >>> b = PointCloud(x=np.ones(3), y=np.zeros(3), z=np.zeros(3))
        >>> arrays = merge_arrays([a, b])
        >>> arrays["x"].tolist()
        [0.0, 0.0, 1.0, 1.0, 1.0]
        >>> sorted(arrays)
        ['crs', 'x', 'y', 'z']
    """
    records = PointRecords.concatenate([cloud.records for cloud in clouds])
    return {"x": records.x, "y": records.y, "z": records.z, "crs": records.crs, **records.attributes}
