# ADR 0002 - one point table, and layers that only look down

- Status: Accepted
- Date: 2026-12-31

## Context

Up to 0.4 the package was a class, `PointCloud`, over modules of functions that passed a dictionary of arrays, a CRS, a
box and a grid to each other as loose values. Every format had its own copy of the checks a window needs, every
operation its own way to attach a column, and a new format or operation meant changing `PointCloud`. Work on more points
than fit in memory was not possible, because nothing said which operations can run on a part.

## Decision

The points travel as one object, and the modules form layers that import only from those below them.

| Layer | Modules | What it holds |
|---|---|---|
| 4 | `convert` | the only door to `pyramids`, behind the `[gis]` extra |
| 3 | `points`, `catalog` | `PointCloud`, one cloud; `Catalog`, many files as one |
| 2 | `io/`, `ops/`, `classify/` | readers and writers; operations and gridding; operations that classify |
| 1 | `records`, `index`, `geometry` | `PointRecords`, the points with their CRS; neighbour search; boxes and grids |
| 0 | `schema`, `errors`, `_crs`, `_registry` | what a dimension is, what can go wrong |

- `ops/` and `classify/` do not import `io/`, and none of the three imports `points` when it runs; `classify/` builds on
  `ops/`. An operation takes a `PointRecords` and returns one, so it runs on a file, a chunk or a tile alike.
- The converter methods of `PointCloud` import `convert` when they are called, and nothing imports `pyramids` before.
- `PointCloud` has no logic of its own. It names an operation, a reader or a method of the point table.
- What can be extended is a class with a registry: `Operation` and `Aggregator`, `Format` with its `Reader` and
  `Writer`. A new one is a subclass, in this package or, through an entry point, in another.
- An operation says how much of a cloud it has to see: a point, its surroundings up to a distance, or everything. That
  is what lets `Catalog` run it over files that are not in memory together.
- A cloud remembers how its file stored the points, and is written back that way.

Tests hold the layers: `tests/test_core_has_no_gdal.py` reads the imports of every module, and measures the facade.

## Consequences

- A format or an operation is added without touching `PointCloud`; `read_file`, `to_file`, `apply` and `Catalog` have it
  at once.
- What an operation gives in parts can be tested against what it gives for the whole, and is, for every one that can run
  in parts.
- The functions of 0.4 that read and write files remain, as short calls to the classes. The helpers of `ops/` that took
  loose arrays are gone.
- There are more classes to learn. `PointCloud` still covers everyday work without them.

## Alternatives

- **PDAL as the engine.** It has more operations and formats, and brings GDAL with it, which
  [ADR-0001](0001-separate-distribution.md) keeps out of the core.
- **Data frames as the point table.** Every column operation for free, but no place for the CRS or for a dimension with
  several values per point, and pandas as a dependency. `to_pandas` and `from_pandas` are the way across.
