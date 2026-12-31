"""The PLY container: header and vertices, whatever they mean."""

from __future__ import annotations

import numpy as np
import pytest

from pointclouds.errors import UnsupportedFormatError
from pointclouds.io.ply import PlyFile

#: Every number type of PLY, in the order they are written below.
POINTS = np.array(
    [(1.5, -2, 3, -4, 5, -6, 7, 8.25), (0.5, 2, 3, 4, 5, 6, 7, 9.75)],
    dtype=[
        ("x", "f4"), ("a", "i1"), ("b", "u1"), ("c", "i2"), ("d", "u2"), ("e", "i4"), ("f", "u4"), ("time", "f8"),
    ],
)  # fmt: skip


class TestPlyFile:
    """Reading and writing the container."""

    @pytest.mark.parametrize("order", ["<", ">"])
    def test_every_number_type_round_trips(self, tmp_path, order):
        """In the type it had, whatever the byte order of the array given."""
        points = POINTS.astype([(name, POINTS.dtype[name].newbyteorder(order)) for name in POINTS.dtype.names])

        back = PlyFile(PlyFile.write(tmp_path / "all.ply", points)).vertices()

        assert back.dtype == POINTS.dtype
        assert back.tolist() == POINTS.tolist()

    def test_elements_before_the_vertices_are_skipped(self, tmp_path):
        """A file may list its cameras first; read from the start, the points would be made of camera bytes."""
        path = tmp_path / "camera.ply"
        header = "ply\nformat binary_big_endian 1.0\nelement camera 2\nproperty double focal\nproperty uchar id\n"
        header += "element vertex 1\nproperty int x\nend_header\n"
        path.write_bytes(header.encode() + bytes(18) + np.array([258], ">i4").tobytes())

        assert PlyFile(path).vertices()["x"].tolist() == [258]

    def test_a_truncated_file_is_refused(self, tmp_path):
        """And says how much of it there is."""
        path = PlyFile.write(tmp_path / "short.ply", POINTS)
        path.write_bytes(path.read_bytes()[:-1])
        ply = PlyFile(path)

        with pytest.raises(UnsupportedFormatError, match="'short.ply' ends after 1 of its 2 vertices"):
            ply.vertices()

    @pytest.mark.parametrize(
        ("declared", "message"),
        [
            ("element face 1\nproperty list uchar int vertex_indices", "has no 'vertex' element"),
            ("element strip 1\nproperty list uchar int n\nelement vertex 1", "unsupported strip property type 'list'"),
        ],
    )
    def test_a_file_without_reachable_vertices_is_refused(self, tmp_path, declared, message):
        """None listed, or behind records whose length is only known by reading them."""
        path = tmp_path / "odd.ply"
        path.write_bytes(f"ply\nformat binary_little_endian 1.0\n{declared}\nend_header\n".encode())
        ply = PlyFile(path)

        with pytest.raises(UnsupportedFormatError, match=message):
            ply.vertices()
