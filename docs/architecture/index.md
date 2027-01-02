---
hide:
  - toc
---

# Architecture

How `pointclouds` is put together: which parts there are, what each one is for, and how they are connected.

In one sentence: a reader turns a file into a table of points, an operation turns a table into another table, and a
writer turns a table into a file. `PointCloud` is the front door to all three.

## The pages

| Page | What it answers |
|---|---|
| This one | What is around the package, its layers and its components |
| [Modules](modules.md) | Which module imports which, and where the libraries come in |
| [Data model](data-model.md) | How points, dimensions, grids and errors are represented |
| [PointCloud and Catalog](facade.md) | The two classes most callers use, and what they hand on to |
| [File formats](formats.md) | Readers, writers, and how the right one is found |
| [Operations](operations.md) | Everything that turns points into other points |
| [Gridding](gridding.md) | From points to a raster |
| [Classification](classification.md) | Ground, noise, heights, shapes, clusters and trees |
| [What happens when](flows.md) | The same parts at work, call by call |

Every class of the package is drawn in full once, private ones included.

## How to read the class diagrams

- `+name type` is an attribute or property, `+name(arguments) type` a method. Only the first three arguments are shown.
- `#_name()` is a hook: private, and there for a subclass to fill in.
- An underlined member belongs to the class itself and not to one object. One in italics is abstract.
- What a parent class shows is not repeated in its subclasses, also where they do it in their own way.
- A box with a name only is drawn in full in another diagram, or adds nothing that its parent does not show.
- Methods that Python calls for you, such as `__len__`, are left out.

```mermaid
%%{init: {"themeVariables": {"lineColor": "#8c8c8c", "signalColor": "#8c8c8c", "transitionColor": "#8c8c8c", "relationColor": "#8c8c8c"}}}%%
classDiagram
    direction LR
    class Parent
    class Child
    class Part
    class Helper
    Parent <|-- Child : is a
    Child *-- Part : holds
    Child ..> Helper : uses
```

Large diagrams can be zoomed with the mouse wheel while <kbd>Ctrl</kbd> is held.

## What is around it

The core needs no GDAL. Everything dashed is an optional extra, and is imported only when it is asked for.

```mermaid
flowchart LR
    user(["Your code"]) --> api
    other(["Packages that add<br/>formats or operations"]) -- "entry points" --> api
    api["<b>pointclouds</b><br/>PointCloud, Catalog, Pipeline"]
    files[("Files<br/>LAS, LAZ, COPC, EPT,<br/>splats, PLY, PCD, text")] <--> api
    server[("A server<br/>COPC and EPT")] --> api
    api --> core["Always installed<br/>numpy, laspy, lazrs, pyproj, scipy"]
    api -. "gis" .-> pyramids["pyramids<br/>rasters, vectors"]
    api -. "cloud" .-> fsspec["fsspec<br/>remote files"]
    api -. "pandas" .-> pandas["pandas<br/>data frames"]
    api -. "zstd" .-> zstd["zstandard<br/>before Python 3.14"]
```

`pointclouds` owns point clouds and `pyramids` owns rasters and vectors;
[ADR-0001](../adr/0001-separate-distribution.md) says why they are two packages.

## The layers

A module imports only from its own layer and those below it. So an operation cannot tell a file from a chunk or a tile:
it knows the point table and nothing above it. There is one exception, `PointCloud.to_dataset` and
`to_feature_collection`: they import `convert` when they are called. [ADR-0002](../adr/0002-one-way-layers.md) is the
decision behind it.

```mermaid
block-beta
    columns 6
    l4["4 Bridge"] convert["convert"]:5
    l3["3 Facade"] points["points<br/>PointCloud"]:3 catalog["catalog<br/>Catalog"]:2
    l2["2 Work"] io["io<br/>readers, writers"]:2
    classify["classify<br/>classifiers"]:1 ops["ops<br/>operations, gridding"]:2
    l1["1 Points"] records["records<br/>PointRecords"]:2
    index["index<br/>neighbours"]:1 geometry["geometry<br/>boxes, grids"]:2
    l0["0 Ground"] schema["schema<br/>dimensions"]:2 errors["errors"]:1 crs["_crs"]:1 registry["_registry"]:1
```

## The components and how they are connected

Getting points in and out:

```mermaid
flowchart TB
    Catalog -- "opens each file with" --> Reader
    Catalog -- "gives" --> PointCloud
    PointCloud -- "asks" --> FORMATS{{"FORMATS<br/>the registry"}}
    FORMATS -- "finds" --> Reader
    FORMATS -- "finds" --> Writer
    Reader -- "builds" --> PointRecords[["PointRecords<br/>the point table"]]
    Reader -- "fills in" --> Encoding["Encoding<br/>how a file stored its points"]
    PointCloud -- "holds one" --> PointRecords
    PointRecords -- "goes to" --> Writer
    Encoding -- "travels with the cloud to" --> Writer
    PointRecords -- "has its types from" --> Schema["Schema<br/>names and types"]
```

Working on them:

```mermaid
flowchart TB
    PointCloud -- "runs" --> Operation
    Catalog -- "runs in parts" --> Operation
    Pipeline -- "is made of" --> Operation
    Classifier["Classifiers and<br/>other annotators"] -- "are" --> Operation
    Operation -- "table in, table out" --> PointRecords[["PointRecords"]]
    PointCloud --> Gridder
    Catalog --> Gridder
    PointCloud --> Triangulator
    PointCloud --> ConcaveHull
    PointCloud --> Inspector["CloudSummary<br/>Inspector"]
    Gridder -- "gives" --> Surface
    Triangulator -- "gives" --> Mesh
    ConcaveHull -- "gives" --> outline["an outline,<br/>x and y"]
    PointRecords -- "keeps" --> SpatialIndex
    Surface -. "convert" .-> pyramids
    Mesh -. "convert" .-> pyramids
```

Three of these can be extended without changing the package. For an operation or an aggregate a subclass is all it
takes: it enters itself in a registry. A format also needs a `Format` that names its reader and writer, and that has to
be registered:

| To add | Write a | It is found by | From another package |
|---|---|---|---|
| a file format | `Reader`, `Writer` and a `Format` | suffix or content | entry point `pointclouds.formats` |
| an operation | subclass of `Operation` with a `kind` | its `kind`, in a saved pipeline | entry point `pointclouds.operations` |
| an aggregate for gridding | subclass of `Aggregator` with a `name` | its name in `to_grid` | importing it is enough |

## What there is

```mermaid
%%{init: {"themeCSS": ".edge {opacity: 1}"}}%%
mindmap
  root((pointclouds))
    Read and write
      LAS and LAZ
      COPC
      EPT, read only
      Gaussian splats
      PLY, PCD, text
    Choose points
      by attribute
      by box, polygon, circle
      by sampling
      outliers
    Change points
      reproject
      move, turn, scale
    Add a column
      ground class
      noise class
      height above ground
      distance to a cloud
      normals and shape
      clusters
      trees
    Make a product
      raster surface
      mesh
      outline
      summary and checks
    Scale up
      windows
      chunks
      catalog of files
      several processes
```

## The rules, and the tests that hold them

The test suite holds these four, so the code cannot move away from them unnoticed. The imports between the lower layers,
such as `records` and `schema`, are not checked by a test.

```mermaid
%%{init: {"themeVariables": {"lineColor": "#8c8c8c", "signalColor": "#8c8c8c", "transitionColor": "#8c8c8c", "relationColor": "#8c8c8c"}}}%%
requirementDiagram
    direction LR
    requirement gdal_free {
        id: R1
        text: "The core imports without GDAL"
        risk: high
        verifymethod: test
    }
    requirement one_way {
        id: R2
        text: "Operations know neither files nor PointCloud"
        risk: high
        verifymethod: test
    }
    requirement thin_facade {
        id: R3
        text: "PointCloud has no logic and names no format"
        risk: medium
        verifymethod: test
    }
    requirement honest_scope {
        id: R4
        text: "In parts an operation gives what it gives for the whole"
        risk: high
        verifymethod: test
    }
    element core_tests {
        type: "test module"
        docref: "tests/test_core_has_no_gdal.py"
    }
    element operation_tests {
        type: "test module"
        docref: "tests/test_every_operation.py"
    }
    core_tests - verifies -> gdal_free
    core_tests - verifies -> one_way
    core_tests - verifies -> thin_facade
    operation_tests - verifies -> honest_scope
```
