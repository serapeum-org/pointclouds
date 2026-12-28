"""Gaussian splat readers and writers: the `.splat` container and the 3DGS `.ply` container.

A Gaussian splat set is a point cloud produced by photogrammetry - N measured 3-D positions plus, per point, an
anisotropic `scale` (3,), a `rotation` quaternion (4, w first), an `opacity` (1,) and an RGB `color` (3,). Neither
container carries a CRS, so a cloud read here has `crs` set to None.

Both formats decode with NumPy alone, matching this package's GDAL-free core. The values are decoded to
render-ready physical units - linear scale, 0-1 opacity, 0-1 color, w-first quaternion - because the stored forms
(log scale, pre-sigmoid opacity, spherical-harmonic DC color, packed rotation bytes) do not draw correctly as-is.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

__all__ = ["SUFFIXES", "read", "read_splat"]

#: File suffixes this module reads and writes - the `.splat` container and the 3DGS `.ply` container.
SUFFIXES = {".splat"}


def read(path: str | Path) -> dict[str, np.ndarray]:
    """Decode a Gaussian splat file into `PointCloud` arrays, dispatching on the suffix.

    Args:
        path: a `.splat` file (the 3DGS `.ply` container is handled by the same entry point once added).

    Returns:
        The mapping of `x`/`y`/`z` and splat attribute arrays, ready to splat into `PointCloud(**mapping)`.

    Raises:
        ValueError: when the suffix is not one this module reads.
    """
    suffix = Path(path).suffix.lower()
    if suffix == ".splat":
        return read_splat(path)
    raise ValueError(f"{Path(path).name!r} is not a Gaussian splat file; expected one of {sorted(SUFFIXES)}")


# One splat is 32 little-endian bytes: position (3 float32), scale (3 float32), RGBA (4 uint8), rotation (4 uint8).
_SPLAT_DTYPE = np.dtype(
    [
        ("position", "<f4", (3,)),
        ("scale", "<f4", (3,)),
        ("rgba", "u1", (4,)),
        ("rotation", "u1", (4,)),
    ]
)


def read_splat(path: str | Path) -> dict[str, np.ndarray]:
    """Decode a `.splat` file into the arrays a `PointCloud` carries.

    The `.splat` layout is 32 bytes per splat: a linear per-axis `scale` and the position are stored as float32
    and pass through unchanged; the RGBA bytes decode to a 0-1 float `color` (RGB) and a 0-1 `opacity` (A); the
    four rotation bytes decode as `(byte - 128) / 128` into a w-first quaternion.

    Args:
        path: the `.splat` file to read.

    Returns:
        A mapping with `x`, `y`, `z` (each `(N,)` float64) and the attribute arrays `scale` `(N, 3)`,
        `rotation` `(N, 4)`, `opacity` `(N,)` and `color` `(N, 3)`, all float32.

    Raises:
        ValueError: when the file size is not a whole multiple of the 32-byte splat record.

    Examples:
        - A one-splat buffer decodes to a single point with 0-1 color and opacity:
            ```python
            >>> import struct, tempfile, os
            >>> raw = struct.pack("<3f", 1.0, 2.0, 3.0) + struct.pack("<3f", 0.1, 0.2, 0.3)
            >>> raw += bytes([255, 128, 0, 204]) + bytes([128, 128, 128, 255])
            >>> path = os.path.join(tempfile.mkdtemp(), "one.splat")
            >>> _ = open(path, "wb").write(raw)
            >>> out = read_splat(path)
            >>> out["x"].tolist(), round(float(out["opacity"][0]), 3)
            ([1.0], 0.8)
            >>> [round(float(c), 3) for c in out["color"][0]]
            [1.0, 0.502, 0.0]

            ```
    """
    data = Path(path).read_bytes()
    if len(data) % _SPLAT_DTYPE.itemsize != 0:
        raise ValueError(
            f"{Path(path).name!r} is not a valid .splat file: its {len(data)} bytes are not a whole multiple "
            f"of the {_SPLAT_DTYPE.itemsize}-byte splat record"
        )
    records = np.frombuffer(data, dtype=_SPLAT_DTYPE)
    position = records["position"].astype(np.float64)
    rgba = records["rgba"].astype(np.float32)
    return {
        "x": position[:, 0],
        "y": position[:, 1],
        "z": position[:, 2],
        "scale": records["scale"].astype(np.float32),
        "rotation": (records["rotation"].astype(np.float32) - 128.0) / 128.0,
        "opacity": rgba[:, 3] / 255.0,
        "color": rgba[:, :3] / 255.0,
    }
