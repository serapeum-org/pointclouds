"""Reading and writing point-cloud files.

Every format is a module with a reader, and most with a writer, on the interfaces of :mod:`pointclouds.io.base`. They
are registered here, in the order they are asked, in :data:`~pointclouds.io.base.FORMATS`, which is where the rest of
the package finds them: LAS/LAZ, COPC, EPT and Gaussian splats (`.splat` and 3DGS `.ply`).

`FORMATS.open(source)` answers with a reader for any of them, and its header, without the caller having to know which.
"""

from __future__ import annotations

from pointclouds.io import copc, ept, las, splat
from pointclouds.io.base import (
    FORMATS,
    ChunkedReader,
    ChunkedWriter,
    Encoding,
    Format,
    FormatRegistry,
    Header,
    Reader,
    Sink,
    Window,
    WindowedReader,
    Writer,
)

__all__ = [
    "FORMATS",
    "ChunkedReader",
    "ChunkedWriter",
    "Encoding",
    "Format",
    "FormatRegistry",
    "Header",
    "Reader",
    "Sink",
    "Window",
    "WindowedReader",
    "Writer",
]

# A COPC file is a LAZ file, so LAS comes first and COPC is found when a window is asked for.
for _fmt in (las.FORMAT, copc.FORMAT, ept.FORMAT, splat.SPLATS, splat.GAUSSIAN_PLY):
    FORMATS.register(_fmt)
