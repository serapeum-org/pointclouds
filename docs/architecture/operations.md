---
hide:
  - toc
---

# Operations

A step such as a filter, a reprojection or a classification is an `Operation`: a small object that holds its settings
and takes a point table. It can be compared, combined, saved to JSON, and run on a cloud, a chunk or a tile. Two hold
data and not only settings, `CloudDistance` and `HeightAboveTerrain`; they cannot be saved, and are equal only to
themselves.

## The base and its families

```mermaid
%%{init: {"themeVariables": {"lineColor": "#8c8c8c", "signalColor": "#8c8c8c", "transitionColor": "#8c8c8c", "relationColor": "#8c8c8c"}}}%%
classDiagram
    direction LR
    class Operation {
        <<abstract>>
        +kind str$
        +label str
        +scope Scope
        +halo float
        +moves bool
        +apply(records) PointRecords*
        +to_spec() dict[str, Any]
        +from_spec(spec) Operation$
    }
    class Scope {
        <<enumeration>>
        POINT
        LOCAL
        GLOBAL
        +widest(scopes) Scope$
    }
    class Selector {
        <<abstract>>
        +select(records) ndarray*
        +mask(records) ndarray
    }
    class Annotator {
        <<abstract>>
        +compute(records) Mapping[str, ndarray]*
    }
    class Transform
    class Resampler
    class AllOf {
        <<frozen dataclass>>
        +parts tuple[Selector, ...]
    }
    class Not {
        <<frozen dataclass>>
        +selector Selector
    }
    class Pipeline {
        <<frozen dataclass>>
        +stages tuple[Operation, ...]
        +stream(chunks) Iterator[PointRecords]
        +to_json() str
        +from_json(text) Pipeline$
    }
    class PointRecords
    Operation --> Scope : says how far it looks
    Operation ..> PointRecords : table in, table out
    AllOf o-- Selector : several, joined by and
    Not o-- Selector : one, turned around
    Pipeline o-- Operation : several, in order
    Operation <|-- Selector
    Operation <|-- Annotator
    Operation <|-- Transform
    Operation <|-- Resampler
    Selector <|-- AllOf
    Selector <|-- Not
    Operation <|-- Pipeline
```

| Family | What it does | A subclass writes |
|---|---|---|
| `Selector` | keeps some points and changes none | `select`, which gives a mask or indices |
| `Annotator` | keeps all points and adds columns | `compute`, which gives the columns |
| `Transform` | moves the points | `apply` |
| `Resampler` | gives other points than it got | `apply` |

Selectors combine: `a & b` is an `AllOf`, and `~a` is a `Not`. A `Pipeline` is itself an operation, so one can be a
stage of another.

## How far an operation looks

An operation says how much of a cloud it has to see. That decides whether it can run on a part, and a test holds every
one of them to it.

```mermaid
flowchart LR
    point["<b>POINT</b><br/>each point by itself"] --> chunks["Runs in chunks"]
    local["<b>LOCAL</b><br/>up to a distance, the halo"] --> tiles["Runs file by file or in tiles,<br/>with a rim that wide"]
    global["<b>GLOBAL</b><br/>the whole cloud"] --> memory["Needs all points in memory"]
```

| Scope | Operations |
|---|---|
| `POINT` | `AttributeIn`, `AttributeRange`, `InBBox`, `InPolygon`, `InCircle`, `Reprojection`, `AffineTransform`, `CloudDistance`, `HeightAboveTerrain` |
| `LOCAL` | `RadiusOutlier`, `PmfGroundClassifier`, and `Normals` and `EigenFeatures` with a radius |
| `GLOBAL` | every sampler, `VoxelCentroid`, `StatisticalOutlier`, `ZhangGroundClassifier`, `AxelssonGroundClassifier`, `HeightAboveGround`, `TreeSegmenter`, `Dbscan`, `ConnectedComponents`, and `Normals` and `EigenFeatures` with a number of neighbours |

`AllOf`, `Not`, `NoiseClassifier` and `Pipeline` take the scope of what they hold. A pipeline that moves points and then
looks at surroundings is `GLOBAL`, because the halo would be measured in the units from before the move.

## Choosing points

### By attribute and by region

`PointCloud.filter` builds the first kind and `PointCloud.clip` the second.

```mermaid
%%{init: {"themeVariables": {"lineColor": "#8c8c8c", "signalColor": "#8c8c8c", "transitionColor": "#8c8c8c", "relationColor": "#8c8c8c"}}}%%
classDiagram
    direction LR
    class AttributeSelector {
        +name str
        +parse(name, wanted, dtype) AttributeSelector$
        +matching(criteria, records, bbox) AllOf$
    }
    class AttributeIn {
        <<frozen dataclass>>
        +values Any
    }
    class AttributeRange {
        <<frozen dataclass>>
        +low float or None
        +high float or None
    }
    class Region {
        +parse(bbox, polygon, circle) Region$
    }
    class InBBox {
        <<frozen dataclass>>
        +bbox BBox or Sequence[float]
    }
    class InPolygon {
        <<frozen dataclass>>
        +ring Any
    }
    class InCircle {
        <<frozen dataclass>>
        +centre tuple[float, float]
        +radius float
    }
    class Selector
    class BBox
    InBBox o-- BBox
    AttributeSelector ..> InBBox : adds one for bbox=
    Selector <|-- AttributeSelector
    AttributeSelector <|-- AttributeIn
    AttributeSelector <|-- AttributeRange
    Selector <|-- Region
    Region <|-- InBBox
    Region <|-- InPolygon
    Region <|-- InCircle
```

### By thinning, and outliers

`PointCloud.decimate` builds a sampler by the name of a method. `VoxelCentroid` makes new points, so it is a
`Resampler`. The outlier selectors choose the outliers; `~` of one keeps the rest.

```mermaid
%%{init: {"themeVariables": {"lineColor": "#8c8c8c", "signalColor": "#8c8c8c", "transitionColor": "#8c8c8c", "relationColor": "#8c8c8c"}}}%%
classDiagram
    direction LR
    class Sampler {
        +parse(method, target, fraction, ...) Sampler or VoxelCentroid$
    }
    class RandomSample {
        <<frozen dataclass>>
        +target int or None
        +fraction float or None
        +seed int or None
    }
    class VoxelSample {
        <<frozen dataclass>>
        +size float
    }
    class PoissonSample {
        <<frozen dataclass>>
        +radius float
        +seed int or None
    }
    class FarthestPointSample {
        <<frozen dataclass>>
        +target int
    }
    class VoxelCentroid {
        <<frozen dataclass>>
        +size float
    }
    class RadiusOutlier {
        <<frozen dataclass>>
        +radius float
        +min_neighbours int
    }
    class StatisticalOutlier {
        <<frozen dataclass>>
        +k int
        +multiplier float
    }
    class Selector
    class Resampler
    Sampler ..> VoxelCentroid : also builds
    Selector <|-- Sampler
    Sampler <|-- RandomSample
    Sampler <|-- VoxelSample
    Sampler <|-- PoissonSample
    Sampler <|-- FarthestPointSample
    Resampler <|-- VoxelCentroid
    Selector <|-- RadiusOutlier
    Selector <|-- StatisticalOutlier
```

## Moving points

```mermaid
%%{init: {"themeVariables": {"lineColor": "#8c8c8c", "signalColor": "#8c8c8c", "transitionColor": "#8c8c8c", "relationColor": "#8c8c8c"}}}%%
classDiagram
    direction LR
    class Reprojection {
        <<frozen dataclass>>
        +target CRS or str or int
        +vertical bool
        +on_invalid Literal[raise, mask, drop]
    }
    class AffineTransform {
        <<frozen dataclass>>
        +matrix Any
    }
    class Transform
    Transform <|-- Reprojection
    Transform <|-- AffineTransform
```

## Products that are not point clouds

These take a point table and give something else, so they are not operations and cannot be a stage of a pipeline.

```mermaid
%%{init: {"themeVariables": {"lineColor": "#8c8c8c", "signalColor": "#8c8c8c", "transitionColor": "#8c8c8c", "relationColor": "#8c8c8c"}}}%%
classDiagram
    direction TB
    class Triangulator {
        <<frozen dataclass>>
        +max_edge float or None
        +triangulate(records) Mesh
    }
    class ConcaveHull {
        <<frozen dataclass>>
        +max_edge float or None
        +ring(records) ndarray
    }
    class CloudSummary
    class ColumnSummary {
        <<frozen dataclass>>
        +dtype dtype
        +count int
        +minimum float
        +maximum float
        +mean float
        +stdev float
        +cells() tuple[str, ...]
    }
    class Inspector {
        <<frozen dataclass>>
        +scale float or None
        +inspect(records) tuple[Problem, ...]
    }
    class Problem {
        <<frozen dataclass>>
        +kind str
        +count int
        +message str
    }
    class Mesh
    class PointRecords
    Triangulator ..> Mesh : gives
    Triangulator ..> PointRecords : takes
    ConcaveHull ..> Triangulator : walks along the edge of its mesh
    CloudSummary *-- ColumnSummary : one for each column
    Inspector ..> Problem : reports
    Inspector ..> PointRecords : looks through
```

Rasters have a page of their own: [Gridding](gridding.md).
