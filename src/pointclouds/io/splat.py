"""Gaussian splat readers and writers: the `.splat` container and the 3DGS `.ply` container.

A Gaussian splat set is a point cloud produced by photogrammetry - N measured 3-D positions plus, per point, an
anisotropic `scale` (3,), a `rotation` quaternion (4, w first), an `opacity` (1,) and an RGB `color` (3,). Neither
container carries a CRS, so a cloud read here has `crs` set to None.

:class:`SplatReader` and :class:`SplatWriter` are for `.splat`, :class:`GaussianPlyReader` and
:class:`GaussianPlyWriter` for `.ply`. The functions do the same with plain arrays.

Both formats decode with NumPy alone, matching this package's GDAL-free core. The values are decoded to
render-ready physical units - linear scale, 0-1 opacity, nominally 0-1 color, w-first quaternion - because the forms
(log scale, pre-sigmoid opacity, spherical-harmonic DC color, packed rotation bytes) do not draw correctly as-is.
"""

from __future__ import annotations

from abc import abstractmethod
from pathlib import Path
from typing import Any, ClassVar

import numpy as np

from pointclouds.errors import MissingDimensionError, UnsupportedFormatError
from pointclouds.io.base import Encoding, Format, WholeReader, Writer
from pointclouds.io.ply import PlyFile
from pointclouds.records import PointRecords
from pointclouds.schema import SPLAT

__all__ = [
    "GAUSSIAN_PLY",
    "SPLATS",
    "SUFFIXES",
    "GaussianPlyReader",
    "GaussianPlyWriter",
    "SplatReader",
    "SplatWriter",
    "read",
    "read_3dgs_ply",
    "read_splat",
    "write",
    "write_3dgs_ply",
    "write_splat",
]


class _SplatSetWriter(Writer):
    """What the two writers share: the four attributes a splat set needs."""

    def write(self, records: PointRecords, path: str | Path, encoding: Encoding | None = None, **options: Any) -> Path:
        """Write splats to a file, replacing it when it exists.

        Args:
            records: the splats; must carry `scale`, `rotation`, `opacity` and `color`.
            path: the file to write.
            encoding: not used; there is one way to store a splat.
            **options: none are known.

        Returns:
            The path written.

        Raises:
            MissingDimensionError: when an attribute is missing. It is also a `ValueError`.
            TypeError: when an option is given.
        """
        self._refuse(options)
        missing = [name for name in SPLAT if name not in records]
        if missing:
            raise MissingDimensionError(
                f"cannot write a Gaussian splat file: the cloud carries no {missing} "
                f"(a splat set needs scale, rotation, opacity and color)"
            )
        return self._encode(records, Path(path))

    @abstractmethod
    def _encode(self, records: PointRecords, path: Path) -> Path:
        """Write a table that has all four attributes."""


class SplatReader(WholeReader):
    """Reads a `.splat` file: 32 bytes per splat, color and rotation in bytes.

    Examples:
        - Position and scale are stored as they are, color to one part in 255:
            ```python
            >>> import tempfile
            >>> columns = {"scale": [[0.5, 1.0, 2.0]], "rotation": [[1.0, 0.0, 0.0, 0.0]], "opacity": [1.0],
            ...            "color": [[1.0, 0.0, 0.2]]}
            >>> splats = PointRecords([1.5], [0.0], [0.0], columns)
            >>> back = SplatReader(SplatWriter().write(splats, Path(tempfile.mkdtemp()) / "one.splat")).read()
            >>> back.x.tolist(), back.column("scale").tolist(), back.column("color").round(3).tolist()
            ([1.5], [[0.5, 1.0, 2.0]], [[1.0, 0.0, 0.20000000298023224]])

            ```
    """

    #: One splat: position and scale in float32, then RGBA and the rotation in bytes.
    RECORD: ClassVar[np.dtype] = np.dtype(
        [("position", "<f4", (3,)), ("scale", "<f4", (3,)), ("rgba", "u1", (4,)), ("rotation", "u1", (4,))]
    )

    def _decode(self) -> PointRecords:
        """Read the file and bring the bytes to 0-1, and to -1 to 1 for the rotation.

        Returns:
            The splats.

        Raises:
            UnsupportedFormatError: when the file is not a whole number of splats.
        """
        path = Path(self.source)
        data = path.read_bytes()
        if len(data) % self.RECORD.itemsize != 0:
            raise UnsupportedFormatError(
                f"{path.name!r} is not a valid .splat file: its {len(data)} bytes are not a whole multiple "
                f"of the {self.RECORD.itemsize}-byte splat record"
            )
        splats = np.frombuffer(data, dtype=self.RECORD)
        rgba = splats["rgba"].astype(np.float32)
        x, y, z = splats["position"].T
        return PointRecords(
            x,
            y,
            z,
            {
                "scale": splats["scale"].astype(np.float32),
                "rotation": (splats["rotation"].astype(np.float32) - 128.0) / 128.0,
                "opacity": rgba[:, 3] / 255.0,
                "color": rgba[:, :3] / 255.0,
            },
        )


class SplatWriter(_SplatSetWriter):
    """Writes a `.splat` file. Color, opacity and rotation are rounded to the bytes the format has for them."""

    def _encode(self, records: PointRecords, path: Path) -> Path:
        """Pack each splat into its 32 bytes."""
        packed = np.zeros(len(records), dtype=SplatReader.RECORD)
        packed["position"] = records.stack().astype(np.float32)
        packed["scale"] = records.column("scale").astype(np.float32)
        packed["rgba"][:, :3] = self._to_bytes(records.column("color") * 255.0)
        packed["rgba"][:, 3] = self._to_bytes(records.column("opacity") * 255.0)
        packed["rotation"] = self._to_bytes(records.column("rotation") * 128.0 + 128.0)
        path.write_bytes(packed.tobytes())
        return path

    @staticmethod
    def _to_bytes(values: np.ndarray) -> np.ndarray:
        """Round to the nearest whole number a byte holds."""
        return np.clip(np.rint(values), 0, 255).astype(np.uint8)


class GaussianPlyReader(WholeReader):
    """Reads a 3-D Gaussian Splatting `.ply` file, the form the training writes.

    The stored forms are brought to plain units: the scale is a logarithm, the opacity comes before the sigmoid, and the
    color is the first term of a spherical harmonic. The color is not clamped, so it can fall slightly outside `[0, 1]`.
    The view-dependent `f_rest_*` fields and any normals are read past.

    A mesh and a plain point file are refused, so the wrong kind of `.ply` is never taken for a splat set.
    """

    #: What a vertex of a splat set carries, in the order it is written.
    FIELDS: ClassVar[tuple[str, ...]] = (
        "x", "y", "z", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3", "opacity",
        "f_dc_0", "f_dc_1", "f_dc_2",
    )  # fmt: skip

    #: The first spherical harmonic, `1 / (2 * sqrt(pi))`, which maps an `f_dc` term to a color centred on 0.5.
    HARMONIC: ClassVar[float] = 0.28209479177387814

    @classmethod
    def reads(cls, source: Any) -> bool:
        """Whether the vertices of a file have what a splat has; plain points are another format.

        Args:
            source: the path of a `.ply` file.

        Returns:
            `True` when every property of a splat is there.

        Examples:
            - A file of plain points:
                ```python
                >>> import tempfile
                >>> from pointclouds.io.ply import PlyWriter
                >>> records = PointRecords([1.0], [2.0], [3.0])
                >>> GaussianPlyReader.reads(PlyWriter().write(records, Path(tempfile.mkdtemp()) / "one.ply"))
                False

                ```
        """
        ply = PlyFile(source)
        return "vertex" in ply.elements and set(cls.FIELDS) <= set(ply.elements["vertex"].names)

    def _decode(self) -> PointRecords:
        """Read the vertices and bring them to plain units."""
        vertices = self._vertices()

        def stack(*fields: str) -> np.ndarray:
            return np.stack([vertices[field].astype(np.float32) for field in fields], axis=1)

        opacity = vertices["opacity"].astype(np.float32)
        return PointRecords(
            vertices["x"],
            vertices["y"],
            vertices["z"],
            {
                "scale": np.exp(stack("scale_0", "scale_1", "scale_2")),
                "rotation": stack("rot_0", "rot_1", "rot_2", "rot_3"),
                "opacity": (1.0 / (1.0 + np.exp(-opacity))).astype(np.float32),
                "color": (0.5 + self.HARMONIC * stack("f_dc_0", "f_dc_1", "f_dc_2")).astype(np.float32),
            },
        )

    def _vertices(self) -> np.ndarray:
        """Read the vertices of a file that is a splat set, or say what it is instead.

        Returns:
            A structured array with a field per property.

        Raises:
            UnsupportedFormatError: when it is a mesh, or a vertex lacks a property.
        """
        ply = PlyFile(self.source)
        name = ply.path.name
        if "face" in ply.elements:
            raise UnsupportedFormatError(
                f"{name!r} has a 'face' element, so it is a mesh .ply, not a 3DGS Gaussian-splat .ply"
            )
        if "vertex" not in ply.elements:
            raise UnsupportedFormatError(f"{name!r} is not a 3DGS Gaussian-splat .ply: it has no 'vertex' element")
        missing = [field for field in self.FIELDS if field not in ply.elements["vertex"].names]
        if missing:
            raise UnsupportedFormatError(
                f"{name!r} is not a 3DGS Gaussian-splat .ply: its vertex element is missing {missing} "
                f"(a 3DGS vertex carries scale_0..2, rot_0..3, opacity and f_dc_0..2)"
            )
        return ply.vertices()


class GaussianPlyWriter(_SplatSetWriter):
    """Writes a 3-D Gaussian Splatting `.ply` file, binary and little-endian."""

    @classmethod
    def writes(cls, records: PointRecords) -> bool:
        """Whether a table is of splats: it has an attribute of one. Whether it has all four is checked on writing.

        Args:
            records: what is to be written.

        Returns:
            `True` when it is.

        Examples:
            - An opacity makes it one:
                ```python
                >>> GaussianPlyWriter.writes(PointRecords([0.0], [0.0], [0.0], {"opacity": [1.0]}))
                True

                ```
        """
        return any(name in records for name in SPLAT)

    def _encode(self, records: PointRecords, path: Path) -> Path:
        """Bring the plain units back to the stored forms."""
        # An opacity of exactly 0 or 1 would be stored as an infinite number.
        opacity = np.clip(records.column("opacity").astype(np.float64), 1e-6, 1.0 - 1e-6)
        scale = np.log(records.column("scale").astype(np.float64))
        color = (records.column("color").astype(np.float64) - 0.5) / GaussianPlyReader.HARMONIC
        columns = (
            records.x, records.y, records.z, *scale.T, *records.column("rotation").T, np.log(opacity / (1.0 - opacity)),
            *color.T,
        )  # fmt: skip
        vertices = np.zeros(len(records), dtype=[(field, "<f4") for field in GaussianPlyReader.FIELDS])
        for field, column in zip(GaussianPlyReader.FIELDS, columns, strict=True):
            vertices[field] = column
        return PlyFile.write(path, vertices)


#: The `.splat` format, as the registry knows it.
SPLATS = Format("splat", frozenset({".splat"}), SplatReader, SplatWriter)

#: The 3DGS `.ply` format, as the registry knows it.
GAUSSIAN_PLY = Format("gaussian-ply", frozenset({".ply"}), GaussianPlyReader, GaussianPlyWriter)

#: File suffixes this module reads and writes - the `.splat` container and the 3DGS `.ply` container.
SUFFIXES = {*SPLATS.suffixes, *GAUSSIAN_PLY.suffixes}


def _is_ply(path: str | Path) -> bool:
    """Whether a path names a `.ply` and not a `.splat`; a path that names neither is refused.

    Args:
        path: the path.

    Returns:
        `True` for `.ply`.

    Raises:
        UnsupportedFormatError: when it ends in neither suffix.
    """
    suffix = Path(path).suffix.lower()
    if suffix not in SUFFIXES:
        raise UnsupportedFormatError(
            f"{Path(path).name!r} is not a Gaussian splat file; expected one of {sorted(SUFFIXES)}"
        )
    return suffix in GAUSSIAN_PLY.suffixes


def _writer_for(path: str | Path) -> Writer:
    """Return the writer for a path."""
    return GaussianPlyWriter() if _is_ply(path) else SplatWriter()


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
    return read_3dgs_ply(path) if _is_ply(path) else read_splat(path)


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
    records = SplatReader(path).read()
    return records.as_dict(records.names)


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
    records = GaussianPlyReader(path).read()
    return records.as_dict(records.names)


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
    return _writer_for(path).write(records, path)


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
    return SplatWriter().write(records, path)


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
    return GaussianPlyWriter().write(records, path)
