# API Reference

::: pointclouds

## PointCloud

::: pointclouds.points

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

::: pointclouds.io.base

## LAS / LAZ engine

The laspy-backed reader behind `PointCloud.read_file`. Most callers never need it directly; it is documented
because the header/record split is part of the package's contract.

::: pointclouds.io.las

## COPC engine (windowed reads)

The spatially-indexed reader behind `PointCloud.read_window`. This is the path a large cloud should be read
through: a bounding box or a target resolution prunes the file's octree, so only the chunks that matter are
fetched and decompressed.

::: pointclouds.io.copc

## EPT engine (windowed reads)

The spatially-indexed reader for Entwine Point Tile datasets, behind `PointCloud.read_window` /
`PointCloud.read_file` when the source is an EPT directory or `ept.json`. Where COPC packs the octree into one
LAZ file, EPT spreads it across a directory of per-node files; the same bounding-box and resolution window prunes
which nodes are fetched. Local and remote (via the `[cloud]` extra); `laszip` and `binary` node encodings.

::: pointclouds.io.ept

## The pyramids boundary

::: pointclouds.convert
