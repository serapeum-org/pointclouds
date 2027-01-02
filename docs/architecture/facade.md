---
hide:
  - toc
---

# PointCloud and Catalog

The two classes most callers use: one cloud, and many files as one.

## PointCloud

One cloud, in memory or still in its file. It has no logic of its own: each method names a reader, an operation or a
method of the point table, and passes the work on.

```mermaid
%%{init: {"themeVariables": {"lineColor": "#8c8c8c", "signalColor": "#8c8c8c", "transitionColor": "#8c8c8c", "relationColor": "#8c8c8c"}}}%%
classDiagram
    direction LR
    class PointCloud {
        +records PointRecords
        +loaded bool
        +source Path or str or FileObject or None
        +x, y, z, intensity ndarray
        +classification, return_number ndarray
        +number_of_returns, scan_angle ndarray
        +point_source_id, gps_time, red ndarray
        +green, blue, nir, user_data ndarray
        +scale, rotation, opacity, color ndarray
        +attributes dict[str, ndarray]
        +crs CRS or None
        +count int
        +bounds tuple
        +dimensions tuple[str, ...]
        +from_records(records, encoding) PointCloud$
        +read_file(path, lazy, bbox, ...) PointCloud$
        +read_window(source, bbox, resolution, ...) PointCloud$
        +iter_chunks(path, points_per_iteration, crs) Iterator[PointCloud]$
        +to_file(path, scales, offsets) Path
        +load() PointCloud
        +describe() CloudSummary
        +check(scale) tuple[Problem, ...]
        +to_array(dimensions) ndarray
        +apply(operation) PointCloud
        +select(points) PointCloud
        +filter(bbox, ...) PointCloud
        +decimate(target, fraction, method, ...) PointCloud
        +clip(bbox, polygon, circle) PointCloud
        +merge(clouds) PointCloud$
        +to_grid(cell_size, dimension, aggregate, ...) Surface
        +classify_ground(method, cell_size, window_cells, ...) ndarray
        +with_crs(crs) PointCloud
        +with_attributes(...) PointCloud
        +to_dataset(cell_size, dimension, aggregate, ...) Any
        +to_feature_collection(dimensions) Any
        +to_structured() ndarray
        +from_structured(array, crs) PointCloud$
        +to_pandas() DataFrame
        +from_pandas(frame, crs) PointCloud$
        +to_mesh(max_edge) Mesh
        +boundary(max_edge) ndarray
        +to_crs(crs, vertical, on_invalid) PointCloud
    }
    class PointRecords
    class Reader
    class Encoding
    class FormatRegistry
    class Operation
    class Gridder
    class Triangulator
    class ConcaveHull
    class CloudSummary
    class Inspector
    PointCloud o-- PointRecords : holds, once loaded
    PointCloud o-- Reader : came from
    PointCloud o-- Encoding : is written back with
    PointCloud ..> FormatRegistry : finds readers and writers through FORMATS
    PointCloud ..> Operation : apply, select
    PointCloud ..> Gridder : to_grid
    PointCloud ..> Triangulator : to_mesh
    PointCloud ..> ConcaveHull : boundary
    PointCloud ..> CloudSummary : describe
    PointCloud ..> Inspector : check
```

### What each method turns into

```mermaid
flowchart LR
    subgraph methods ["PointCloud"]
        filter
        clip
        decimate
        to_crs
        classify_ground
        to_grid
        to_mesh
        boundary
        describe
        check
        to_file
    end
    filter --> AttributeSelector["AllOf of AttributeIn<br/>and AttributeRange"]
    clip --> Region["InBBox<br/>InPolygon<br/>InCircle"]
    decimate --> Sampler["Sampler<br/>or VoxelCentroid"]
    to_crs --> Reprojection
    classify_ground --> GroundClassifier
    to_grid --> Gridder
    to_mesh --> Triangulator
    boundary --> ConcaveHull
    describe --> CloudSummary
    check --> Inspector
    to_file --> Writer
    AttributeSelector --> apply{{"apply(operation)"}}
    Region --> apply
    Sampler --> apply
    Reprojection --> apply
    apply --> new["a new PointCloud"]
    Gridder --> Surface
    Triangulator --> Mesh
    ConcaveHull --> ring["a ring of x, y"]
    GroundClassifier --> codes["a class per point"]
```

### Lazy until asked

A cloud read from LAS, COPC or EPT knows its header only. The points are read the first time one of them is needed.
`crs`, `count`, `bounds` and `dimensions` come from the header and leave it lazy.

```mermaid
%%{init: {"themeVariables": {"lineColor": "#8c8c8c", "signalColor": "#8c8c8c", "transitionColor": "#8c8c8c", "relationColor": "#8c8c8c"}}}%%
stateDiagram-v2
    direction LR
    state "Lazy: header only" as Lazy
    state "Loaded: points in memory" as Loaded
    [*] --> Lazy : read_file
    Lazy --> Loaded : x, len, any step
```

Everything else starts out loaded: `read_window`, `PointCloud(x, y, z)`, and `read_file` of a format without a header to
read first. A step never changes a cloud; it gives a new one.

## Catalog

Many files as one cloud, known by their headers. It reads a file when it gets to it, and where an operation looks at the
surroundings of a point it reads a rim from the files next to it.

```mermaid
%%{init: {"themeVariables": {"lineColor": "#8c8c8c", "signalColor": "#8c8c8c", "transitionColor": "#8c8c8c", "relationColor": "#8c8c8c"}}}%%
classDiagram
    direction TB
    class Catalog {
        +files tuple
        +count int
        +crs CRS or None
        +bounds BBox
        +from_directory(path, pattern, dimensions) Catalog$
        +read() PointCloud
        +window(bbox, resolution) PointCloud
        +tiles(size, buffer) Iterator[Tile]
        +apply(operation, tile_size, executor) Iterator[PointRecords]
        +to_file(path, operation, tile_size, ...) Path
        +to_grid(cell_size, aggregate, operation, ...) Surface
    }
    class CatalogFile {
        <<frozen dataclass>>
        +reader Reader
        +bounds BBox or None
        +count int
        +dimensions tuple[str, ...] or None
        +open(source, dimensions) CatalogFile$
        +read() PointRecords
        +chunks(size) Iterator[PointRecords]
        +within(box, resolution) PointRecords
        +near(box) bool
    }
    class Tile {
        <<frozen dataclass>>
        +core BBox
        +buffer float
        +files tuple[CatalogFile, ...]
        +grid GridGeometry
        +place tuple[int, int]
        +records PointRecords
        +owned ndarray
        +run(operation) Iterator[PointRecords]
    }
    class _WholeFile {
        <<frozen dataclass>>
        +file CatalogFile
        +others tuple[CatalogFile, ...]
        +buffer float or None
        +run(operation) Iterator[PointRecords]
    }
    class Reader
    class BBox
    class GridGeometry
    class Operation
    Catalog *-- CatalogFile : one for each file
    CatalogFile *-- Reader
    CatalogFile o-- BBox : bounds
    Tile o-- CatalogFile : those it touches
    Tile *-- GridGeometry : the grid it is a cell of
    _WholeFile *-- CatalogFile
    Catalog ..> Tile : cuts into
    Catalog ..> _WholeFile : works through
    Tile ..> Operation : runs
    _WholeFile ..> Operation : runs
```

`Tile` and `_WholeFile` are the two ways to cut the work, and both have a `run`. Which one is used follows from what the
operation says it needs to see; [the flow of `Catalog.apply`](flows.md#an-operation-over-many-files) shows the choice.
