"""Gaussian splat readers and writers: the `.splat` container and the 3DGS `.ply` container.

A Gaussian splat set is a point cloud produced by photogrammetry - N measured 3-D positions plus, per point, an
anisotropic `scale` (3,), a `rotation` quaternion (4, w first), an `opacity` (1,) and an RGB `color` (3,). Neither
container carries a CRS, so a cloud read here has `crs` set to None.

Both formats decode with NumPy alone, matching this package's GDAL-free core. The values are decoded to
render-ready physical units - linear scale, 0-1 opacity, nominally 0-1 color, w-first quaternion - because the forms
(log scale, pre-sigmoid opacity, spherical-harmonic DC color, packed rotation bytes) do not draw correctly as-is.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from pointclouds.errors import MissingDimensionError, UnsupportedFormatError
from pointclouds.records import PointRecords
from pointclouds.schema import SPLAT

__all__ = ["SUFFIXES", "read", "read_3dgs_ply", "read_splat", "write", "write_3dgs_ply", "write_splat"]

_SPLAT_SUFFIX = ".splat"
_PLY_SUFFIX = ".ply"

#: File suffixes this module reads and writes - the `.splat` container and the 3DGS `.ply` container.
SUFFIXES = {_SPLAT_SUFFIX, _PLY_SUFFIX}

#: The SH band-0 constant, `1 / (2 * sqrt(pi))`, that maps a 3DGS `f_dc` term to a `0.5`-centred color.
_SH_C0 = 0.28209479177387814


def read(path: str | Path) -> dict[str, np.ndarray]:
    """Decode a Gaussian splat file into `PointCloud` arrays, dispatching on the suffix.

    Args:
        path: a `.splat` file or a 3DGS `.ply` file; the suffix selects the decoder.

    Returns:
        The mapping of `x`/`y`/`z` and splat attribute arrays, ready to splat into `PointCloud(**mapping)`.

    Raises:
        UnsupportedFormatError: when the suffix is not one this module reads.

    Examples:
        - The suffix picks the decoder:
            ```python
            >>> import tempfile
            >>> from pathlib import Path
            >>> import numpy as np
            >>> splat = {"x": np.zeros(1), "y": np.zeros(1), "z": np.ones(1), "scale": np.array([[0.1, 0.2, 0.4]]),
            ...          "rotation": np.array([[1.0, 0.0, 0.0, 0.0]]), "opacity": np.array([0.5]),
            ...          "color": np.array([[1.0, 0.0, 0.0]])}
            >>> path = Path(tempfile.mkdtemp()) / "one.ply"
            >>> _ = write(path, **splat)
            >>> read(path)["scale"].round(3).tolist()
            [[0.10000000149011612, 0.20000000298023224, 0.4000000059604645]]

            ```
    """
    suffix = Path(path).suffix.lower()
    if suffix == _SPLAT_SUFFIX:
        return read_splat(path)
    if suffix == _PLY_SUFFIX:
        return read_3dgs_ply(path)
    raise UnsupportedFormatError(
        f"{Path(path).name!r} is not a Gaussian splat file; expected one of {sorted(SUFFIXES)}"
    )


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
        UnsupportedFormatError: when the file size is not a whole multiple of the 32-byte splat record.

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
        raise UnsupportedFormatError(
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


# PLY scalar property types mapped to NumPy type codes (byte order is prefixed from the header's format line).
_PLY_TYPES = {
    "char": "i1",
    "int8": "i1",
    "uchar": "u1",
    "uint8": "u1",
    "short": "i2",
    "int16": "i2",
    "ushort": "u2",
    "uint16": "u2",
    "int": "i4",
    "int32": "i4",
    "uint": "u4",
    "uint32": "u4",
    "float": "f4",
    "float32": "f4",
    "double": "f8",
    "float64": "f8",
}

# The per-vertex properties a 3DGS `.ply` must carry (xyz, log-scale, w-first quaternion, pre-sigmoid opacity, SH DC).
_PLY_REQUIRED = (
    "x",
    "y",
    "z",
    "scale_0",
    "scale_1",
    "scale_2",
    "rot_0",
    "rot_1",
    "rot_2",
    "rot_3",
    "opacity",
    "f_dc_0",
    "f_dc_1",
    "f_dc_2",
)


def _parse_ply_header(data: bytes) -> tuple[str, int, dict[str, list]]:
    """Split a PLY file's ASCII header from its body and parse the element/property declarations.

    Args:
        data: the whole file's bytes.

    Returns:
        `(format, body_offset, elements)` - the format token (`binary_little_endian` / `binary_big_endian` /
        `ascii`), the byte offset where the body begins, and a mapping of element name to
        `[count, [(property_name, property_type), ...]]` (a `list` property records its type as `"list"`).

    Raises:
        UnsupportedFormatError: when the `ply` magic, the `format` line or the `end_header` terminator is missing.
    """
    if data[:3] != b"ply":
        raise UnsupportedFormatError("not a PLY file: it does not start with the 'ply' magic line")
    end = data.find(b"end_header")
    if end == -1:
        raise UnsupportedFormatError("not a valid PLY file: no 'end_header' line")
    body_offset = data.find(b"\n", end) + 1
    fmt: str | None = None
    elements: dict[str, list] = {}
    current: str | None = None
    for line in data[:body_offset].decode("ascii", errors="replace").splitlines():
        parts = line.split()
        if not parts:
            continue
        if parts[0] == "format":
            fmt = parts[1]
        elif parts[0] == "element":
            current = parts[1]
            elements[current] = [int(parts[2]), []]
        elif parts[0] == "property" and current is not None:
            name, ply_type = (parts[-1], "list") if parts[1] == "list" else (parts[2], parts[1])
            elements[current][1].append((name, ply_type))
        elif parts[0] == "end_header":
            break
    if fmt is None:
        raise UnsupportedFormatError("not a valid PLY file: the header has no 'format' line")
    return fmt, body_offset, elements


def read_3dgs_ply(path: str | Path) -> dict[str, np.ndarray]:
    """Decode a 3-D Gaussian Splatting `.ply` file into the arrays a `PointCloud` carries.

    The vertex element's fields are decoded to render-ready units: the position passes through; the log-scale
    `scale_0..2` is exponentiated to a linear `scale` `(N, 3)`; the quaternion `rot_0..3` is carried w-first
    unchanged; the pre-sigmoid `opacity` is passed through a logistic sigmoid to `0-1`; and the band-0
    spherical-harmonic `f_dc_0..2` becomes a nominally `0-1` `color` via `0.5 + 0.28209479 * f_dc`. The color is
    not clamped, so the SH reconstruction can fall slightly outside `[0, 1]`; a renderer clamps at draw time. The
    view-dependent `f_rest_*` fields and any vertex normals are read past and ignored.

    A mesh `.ply` (one with a `face` element) and a plain vertex `.ply` (one whose vertices lack the splat
    fields) are rejected, so this reader never silently accepts the wrong kind of `.ply`.

    Args:
        path: the 3DGS `.ply` file to read. Must be binary (little- or big-endian); ASCII PLY is not supported.

    Returns:
        A mapping with `x`, `y`, `z` (each `(N,)` float64) and the attribute arrays `scale` `(N, 3)`,
        `rotation` `(N, 4)`, `opacity` `(N,)` and `color` `(N, 3)`, all float32.

    Raises:
        UnsupportedFormatError: when the file is not a PLY, has a `face` element (a mesh, not a splat set), is
            missing the required 3DGS vertex fields, is ASCII, or declares a vertex property type this reader
            does not know.

    Examples:
        - The stored log-scale and logit opacity come back in plain units:
            ```python
            >>> import tempfile
            >>> from pathlib import Path
            >>> import numpy as np
            >>> splat = {"x": np.zeros(1), "y": np.zeros(1), "z": np.ones(1), "scale": np.array([[0.1, 0.2, 0.4]]),
            ...          "rotation": np.array([[1.0, 0.0, 0.0, 0.0]]), "opacity": np.array([0.5]),
            ...          "color": np.array([[1.0, 0.0, 0.0]])}
            >>> path = Path(tempfile.mkdtemp()) / "one.ply"
            >>> _ = write_3dgs_ply(path, **splat)
            >>> arrays = read_3dgs_ply(path)
            >>> round(float(arrays["opacity"][0]), 3), round(float(arrays["scale"][0, 2]), 3)
            (0.5, 0.4)

            ```
    """
    data = Path(path).read_bytes()
    fmt, body_offset, elements = _parse_ply_header(data)
    name = Path(path).name
    if "face" in elements:
        raise UnsupportedFormatError(
            f"{name!r} has a 'face' element, so it is a mesh .ply, not a 3DGS Gaussian-splat .ply"
        )
    if "vertex" not in elements:
        raise UnsupportedFormatError(f"{name!r} is not a 3DGS Gaussian-splat .ply: it has no 'vertex' element")
    count, properties = elements["vertex"]
    present = {prop for prop, _ in properties}
    missing = [field for field in _PLY_REQUIRED if field not in present]
    if missing:
        raise UnsupportedFormatError(
            f"{name!r} is not a 3DGS Gaussian-splat .ply: its vertex element is missing {missing} "
            f"(a 3DGS vertex carries scale_0..2, rot_0..3, opacity and f_dc_0..2)"
        )
    if fmt == "ascii":
        raise UnsupportedFormatError(f"{name!r} is an ASCII PLY; 3DGS Gaussian-splat .ply files are binary")
    order = {"binary_little_endian": "<", "binary_big_endian": ">"}[fmt]
    try:
        record = np.dtype([(prop, order + _PLY_TYPES[ply_type]) for prop, ply_type in properties])
    except KeyError as exc:
        raise UnsupportedFormatError(f"{name!r} declares an unsupported vertex property type {exc.args[0]!r}") from None
    records = np.frombuffer(data, dtype=record, count=count, offset=body_offset)

    def _stack(*fields: str) -> np.ndarray:
        return np.stack([records[field].astype(np.float32) for field in fields], axis=1)

    position = np.stack([records["x"], records["y"], records["z"]], axis=1).astype(np.float64)
    opacity = records["opacity"].astype(np.float32)
    return {
        "x": position[:, 0],
        "y": position[:, 1],
        "z": position[:, 2],
        "scale": np.exp(_stack("scale_0", "scale_1", "scale_2")),
        "rotation": _stack("rot_0", "rot_1", "rot_2", "rot_3"),
        "opacity": (1.0 / (1.0 + np.exp(-opacity))).astype(np.float32),
        "color": (0.5 + _SH_C0 * _stack("f_dc_0", "f_dc_1", "f_dc_2")).astype(np.float32),
    }


# The per-vertex property order a 3DGS `.ply` is written with (the minimal set this reader also requires).
_PLY_WRITE_FIELDS = _PLY_REQUIRED


def write(
    path: str | Path,
    *,
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    scale: np.ndarray,
    rotation: np.ndarray,
    opacity: np.ndarray,
    color: np.ndarray,
) -> Path:
    """Write a Gaussian splat cloud to `path`, dispatching on the suffix (`.splat` or 3DGS `.ply`).

    Args:
        path: destination; the suffix decides the container.
        x: `(N,)` x-coordinates.
        y: `(N,)` y-coordinates.
        z: `(N,)` z-coordinates.
        scale: `(N, 3)` linear per-axis scale.
        rotation: `(N, 4)` w-first quaternion.
        opacity: `(N,)` opacity in `0-1`.
        color: `(N, 3)` RGB in `0-1`.

    Returns:
        The path written, as a :class:`~pathlib.Path`.

    Raises:
        ValueError: when the suffix is not a splat container, or an attribute array is absent (empty).

    Examples:
        - The suffix picks the container:
            ```python
            >>> import tempfile
            >>> from pathlib import Path
            >>> import numpy as np
            >>> splat = {"x": np.zeros(1), "y": np.zeros(1), "z": np.ones(1), "scale": np.array([[0.1, 0.2, 0.4]]),
            ...          "rotation": np.array([[1.0, 0.0, 0.0, 0.0]]), "opacity": np.array([0.5]),
            ...          "color": np.array([[1.0, 0.0, 0.0]])}
            >>> path = Path(tempfile.mkdtemp()) / "one.splat"
            >>> write(path, **splat).stat().st_size  # one 32-byte record
            32

            ```
    """
    records = PointRecords(
        x, y, z, {"scale": scale, "rotation": rotation, "opacity": opacity, "color": color}, cast=False
    )
    return _write_records(path, records)


def _splat_columns(records: PointRecords) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return the `scale`, `rotation`, `opacity` and `color` columns, or name the ones that are missing.

    Args:
        records: the points to be written.

    Returns:
        The four splat columns, in :data:`~pointclouds.schema.SPLAT` order.

    Raises:
        MissingDimensionError: when the table does not carry all four.
    """
    missing = [name for name in SPLAT if name not in records]
    if missing:
        raise MissingDimensionError(
            f"cannot write a Gaussian splat file: the cloud carries no {missing} "
            f"(a splat set needs scale, rotation, opacity and color)"
        )
    scale, rotation, opacity, color = (records.column(name) for name in SPLAT)
    return scale, rotation, opacity, color


def _write_records(path: str | Path, records: PointRecords) -> Path:
    """Write a splat table to `path`, the suffix picking the `.splat` or 3DGS `.ply` container.

    Args:
        path: destination; the suffix decides the container.
        records: the points to write; must carry the four splat attributes.

    Returns:
        The path written.

    Raises:
        UnsupportedFormatError: when the suffix is not a splat container.
        MissingDimensionError: when the table lacks a splat attribute.
    """
    writers = {_SPLAT_SUFFIX: _write_splat_records, _PLY_SUFFIX: _write_ply_records}
    suffix = Path(path).suffix.lower()
    if suffix not in writers:
        raise UnsupportedFormatError(
            f"{Path(path).name!r} is not a Gaussian splat file; expected one of {sorted(SUFFIXES)}"
        )
    return writers[suffix](path, records)


def _write_splat_records(path: str | Path, records: PointRecords) -> Path:
    """Write a splat table as a `.splat` file. See :func:`write_splat` for the encoding."""
    scale, rotation, opacity, color = _splat_columns(records)
    packed = np.zeros(len(records), dtype=_SPLAT_DTYPE)
    packed["position"] = records.stack().astype(np.float32)
    packed["scale"] = scale.astype(np.float32)
    packed["rgba"][:, :3] = np.clip(np.rint(color * 255.0), 0, 255).astype(np.uint8)
    packed["rgba"][:, 3] = np.clip(np.rint(opacity * 255.0), 0, 255).astype(np.uint8)
    packed["rotation"] = np.clip(np.rint(rotation * 128.0 + 128.0), 0, 255).astype(np.uint8)
    Path(path).write_bytes(packed.tobytes())
    return Path(path)


def _write_ply_records(path: str | Path, records: PointRecords) -> Path:
    """Write a splat table as a 3DGS `.ply` file. See :func:`write_3dgs_ply` for the encoding."""
    scale, rotation, opacity, color = _splat_columns(records)
    scale_log = np.log(scale.astype(np.float64))
    clamped = np.clip(opacity.astype(np.float64), 1e-6, 1.0 - 1e-6)
    f_dc = (color.astype(np.float64) - 0.5) / _SH_C0
    rotation = rotation.astype(np.float32)

    table = np.zeros(len(records), dtype=np.dtype([(field, "<f4") for field in _PLY_WRITE_FIELDS]))
    table["x"], table["y"], table["z"] = records.x, records.y, records.z
    for axis in range(3):
        table[f"scale_{axis}"] = scale_log[:, axis]
        table[f"f_dc_{axis}"] = f_dc[:, axis]
    for axis in range(4):
        table[f"rot_{axis}"] = rotation[:, axis]
    table["opacity"] = np.log(clamped / (1.0 - clamped))

    header = ["ply", "format binary_little_endian 1.0", f"element vertex {len(records)}"]
    header += [f"property float {field}" for field in _PLY_WRITE_FIELDS]
    header += ["end_header", ""]
    with open(path, "wb") as handle:
        handle.write("\n".join(header).encode("ascii"))
        handle.write(table.tobytes())
    return Path(path)


def write_splat(
    path: str | Path,
    *,
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    scale: np.ndarray,
    rotation: np.ndarray,
    opacity: np.ndarray,
    color: np.ndarray,
) -> Path:
    """Write a splat cloud to a `.splat` file (the inverse of :func:`read_splat`).

    The position and the linear scale are stored as float32; the `0-1` color and opacity are quantised to the
    RGBA bytes (`round(v * 255)`) and the w-first quaternion to the rotation bytes (`round(q * 128 + 128)`), so
    a round-trip is exact for position and scale and within one byte step for color, opacity and rotation.

    Args:
        path: destination `.splat` file.
        x: `(N,)` x-coordinates.
        y: `(N,)` y-coordinates.
        z: `(N,)` z-coordinates.
        scale: `(N, 3)` linear per-axis scale.
        rotation: `(N, 4)` w-first quaternion.
        opacity: `(N,)` opacity in `0-1`.
        color: `(N, 3)` RGB in `0-1`.

    Returns:
        The path written, as a :class:`~pathlib.Path`.

    Raises:
        ValueError: when any of `scale`, `rotation`, `opacity` or `color` is absent (empty).

    Examples:
        - Color survives to within one byte step:
            ```python
            >>> import tempfile
            >>> from pathlib import Path
            >>> import numpy as np
            >>> splat = {"x": np.zeros(1), "y": np.zeros(1), "z": np.ones(1), "scale": np.array([[0.1, 0.2, 0.4]]),
            ...          "rotation": np.array([[1.0, 0.0, 0.0, 0.0]]), "opacity": np.array([0.5]),
            ...          "color": np.array([[1.0, 0.0, 0.0]])}
            >>> path = Path(tempfile.mkdtemp()) / "one.splat"
            >>> read_splat(write_splat(path, **splat))["color"].tolist()
            [[1.0, 0.0, 0.0]]

            ```
    """
    records = PointRecords(
        x, y, z, {"scale": scale, "rotation": rotation, "opacity": opacity, "color": color}, cast=False
    )
    return _write_splat_records(path, records)


def write_3dgs_ply(
    path: str | Path,
    *,
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    scale: np.ndarray,
    rotation: np.ndarray,
    opacity: np.ndarray,
    color: np.ndarray,
) -> Path:
    """Write a splat cloud to a binary little-endian 3DGS `.ply` file (the inverse of :func:`read_3dgs_ply`).

    The render-ready values are converted back to the 3DGS stored forms - `log(scale)`, the logit (inverse
    sigmoid) of the opacity, and `(color - 0.5) / 0.28209479` for the SH DC term - so :func:`read_3dgs_ply`
    recovers the arrays. Opacity is clamped just inside `(0, 1)` first, so a `0` or `1` opacity does not become
    an infinite logit in the file.

    Args:
        path: destination `.ply` file.
        x: `(N,)` x-coordinates.
        y: `(N,)` y-coordinates.
        z: `(N,)` z-coordinates.
        scale: `(N, 3)` linear per-axis scale (must be positive, as `log` is taken).
        rotation: `(N, 4)` w-first quaternion.
        opacity: `(N,)` opacity in `0-1`.
        color: `(N, 3)` RGB in `0-1`.

    Returns:
        The path written, as a :class:`~pathlib.Path`.

    Raises:
        ValueError: when any of `scale`, `rotation`, `opacity` or `color` is absent (empty).

    Examples:
        - The file is a binary PLY with the 3DGS fields:
            ```python
            >>> import tempfile
            >>> from pathlib import Path
            >>> import numpy as np
            >>> splat = {"x": np.zeros(1), "y": np.zeros(1), "z": np.ones(1), "scale": np.array([[0.1, 0.2, 0.4]]),
            ...          "rotation": np.array([[1.0, 0.0, 0.0, 0.0]]), "opacity": np.array([0.5]),
            ...          "color": np.array([[1.0, 0.0, 0.0]])}
            >>> path = Path(tempfile.mkdtemp()) / "one.ply"
            >>> write_3dgs_ply(path, **splat).read_bytes().splitlines()[1]
            b'format binary_little_endian 1.0'

            ```
    """
    records = PointRecords(
        x, y, z, {"scale": scale, "rotation": rotation, "opacity": opacity, "color": color}, cast=False
    )
    return _write_ply_records(path, records)
