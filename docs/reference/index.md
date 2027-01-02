# API Reference

Every class and function, with its arguments and examples. How the classes fit together is drawn in
[Architecture](../architecture/index.md).

::: pointclouds

## PointCloud

::: pointclouds.points

## Many files

A survey in tiles, read and processed as one cloud without having it in memory:

```python
from pointclouds import Catalog, Pipeline
from pointclouds.ops.filter import AttributeIn
from pointclouds.ops.outliers import RadiusOutlier

catalog = Catalog.from_directory("tiles")
catalog.count, catalog.bounds, catalog.crs                       # from the headers

ground = Pipeline((AttributeIn("classification", 2), ~RadiusOutlier(radius=2.0, min_neighbours=3)))
dtm = catalog.to_grid(cell_size=1.0, aggregate="min", operation=ground)
catalog.to_file("ground.laz", ground)
```

`apply`, `to_file` and `to_grid` take an `executor`, to work on several files at a time:

```python
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

if __name__ == "__main__":
    with ProcessPoolExecutor(mp_context=get_context("spawn")) as pool:
        catalog.to_file("ground.laz", ground, executor=pool)
```

A pool that forks its processes, which is the default on Linux before Python 3.14, is refused: the threads that
decompress LAZ do not survive a fork, and the work would never end. An operation that has to see the whole cloud is
refused as well.

::: pointclouds.catalog

## The point table

The coordinates, attributes and CRS behind a `PointCloud`, held as one object. Every reader builds one, every writer
takes one, and the operations work on it.

::: pointclouds.records

## Geometry

The value types passed around instead of loose tuples: an extent, a raster grid, a gridded surface and a mesh.

::: pointclouds.geometry

## Operations

Every step that turns one cloud into another is an object: `PointCloud.filter`, `clip` and `decimate` build one, and
`PointCloud.apply` runs any of them. An operation can be stored, combined with others, and written to JSON.

::: pointclouds.ops.base

### Select by attribute

::: pointclouds.ops.filter

### Select by region

::: pointclouds.ops.clip

### Thin

::: pointclouds.ops.decimate

### Find outliers

::: pointclouds.ops.outliers

### Reproject

::: pointclouds.ops.reproject

### Move, turn and scale

::: pointclouds.ops.affine

### Pipelines

::: pointclouds.ops.pipeline

## Gridding

`PointCloud.to_grid` puts three choices together, each of which can be replaced on its own: the window, the aggregate
and the column.

::: pointclouds.ops.grid

### Aggregates

::: pointclouds.ops.aggregate

### Windows

::: pointclouds.ops.windows

## Summary and checks

::: pointclouds.ops.summary

## Classification

A classifier gives every point an ASPRS class code. `PointCloud.classify_ground` returns the codes;
`PointCloud.apply` returns the cloud carrying them.

::: pointclouds.classify.base

### Ground

::: pointclouds.classify.ground

### Height above ground

::: pointclouds.classify.height

### Distance to another cloud

::: pointclouds.classify.distance

### Shape around each point

::: pointclouds.classify.features

### Clusters

::: pointclouds.classify.clusters

### Noise

::: pointclouds.classify.noise

### Trees

::: pointclouds.classify.trees

## Triangulation and outline

::: pointclouds.ops.triangulate

::: pointclouds.ops.boundary

## Dimensions

Which per-point dimensions exist, what each is called, and the dtype it is stored as.

::: pointclouds.schema

## Spatial index

::: pointclouds.index

## Errors

::: pointclouds.errors

## File formats

What every format fills in, and the registry that finds the right one for a source. A format is added by writing a
reader or a writer on one of these interfaces; another package advertises it in the entry-point group
`pointclouds.formats`.

| Format | Reads | Header first | Writes | CRS | From a URL |
|---|---|---|---|---|---|
| LAS, LAZ | in chunks | yes | in parts | yes | no |
| COPC | in windows | yes | whole, as `.copc.laz` | yes | yes |
| EPT | in windows | yes | no | yes | yes |
| `.splat`, 3DGS `.ply` | whole | no | whole | no | no |
| plain `.ply`, `.pcd` | whole | no | whole | in a comment | no |
| `.xyz`, `.txt`, `.csv` | whole | no | whole | no | no |

A caller who does not know what a source is opens it and asks the reader what it can do:

```python
from pointclouds.io import FORMATS, Window, WindowedReader

reader = FORMATS.open(address)              # a path of any format; a URL of COPC or EPT; an open COPC file
reader.header.count, reader.header.bounds, reader.header.crs

if isinstance(reader, WindowedReader):      # it has an index, so a part costs only that part
    part = reader.window(Window(box, resolution=spacing, dimensions=("intensity",)))
else:                                       # it has none, so it has to be read whole
    everything = reader.read()
```

Both give a `PointRecords`; `PointCloud.from_records` makes a cloud of it. A URL needs the `[cloud]` extra, and is read
in parts only, so a plain LAS or LAZ file has to be downloaded first.

::: pointclouds.io.base

::: pointclouds.io.remote

## LAS / LAZ engine

The laspy-backed reader and writer behind `PointCloud.read_file` and `PointCloud.to_file`. The writer also takes the
points a table at a time, so a file larger than memory can be written, and rewritten from itself:

```python
from pointclouds.io.las import LasReader, LasWriter

reader = LasReader("tile.laz")
template = next(reader.iter_chunks(1))      # which attributes the new file has; the point itself is not written
with LasWriter().open("ground.laz", template, reader.encoding) as sink:
    for chunk in reader.iter_chunks(1_000_000):
        sink.write(chunk.take(chunk.column("classification") == 2))
```

::: pointclouds.io.las

## COPC engine (windowed reads)

The spatially-indexed reader behind `PointCloud.read_window`. This is the path a large cloud should be read
through: a bounding box or a target resolution prunes the file's octree, so only the chunks that matter are
fetched and decompressed.

`cloud.to_file("tile.copc.laz")` writes one: any LAZ reader reads it whole, and those that know the index read a part.

::: pointclouds.io.copc

::: pointclouds.io.octree

## EPT engine (windowed reads)

The spatially-indexed reader for Entwine Point Tile datasets, behind `PointCloud.read_window` /
`PointCloud.read_file` when the source is an EPT directory or `ept.json`. Where COPC packs the octree into one
LAZ file, EPT spreads it across a directory of per-node files; the same bounding-box and resolution window prunes
which nodes are fetched. Local and remote (via the `[cloud]` extra); `laszip`, `binary` and `zstandard` node encodings,
the last with the `[zstd]` extra before Python 3.14.

::: pointclouds.io.ept

## Gaussian splats

::: pointclouds.io.splat

## Exchange formats

What other programs read and write: plain `.ply`, the `.pcd` of the Point Cloud Library, and text as `.xyz`, `.txt` or
`.csv`. All of them are read whole. Every attribute is written, in full precision; `.ply` and `.pcd` keep the CRS in a
comment, and for text `PointCloud.with_crs` says which one it is.

::: pointclouds.io.ply

::: pointclouds.io.pcd

::: pointclouds.io.text

## The pyramids boundary

::: pointclouds.convert
