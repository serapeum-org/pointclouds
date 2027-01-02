---
hide:
  - toc
---

# Classification

Almost everything here is an `Annotator`: it keeps the points and adds columns. From noise to trees the steps build on
each other through those columns and not through calls, so each can be replaced, or its result read from a file.

```mermaid
flowchart TB
    raw[["Points"]] --> noise["NoiseClassifier"]
    noise -- "classification 7" --> clean["Leave noise out<br/>with a selector"]
    clean --> ground["GroundClassifier"]
    ground -- "classification 2" --> height["HeightAboveGround"]
    ground -- "classification 2" --> dtm["to_grid of the ground:<br/>a terrain model"]
    dtm -- "Surface" --> terrain["HeightAboveTerrain"]
    height -- "height_above_ground" --> trees["TreeSegmenter"]
    terrain -- "height_above_ground" --> trees
    trees -- "tree_id" --> result[["Points with a tree each"]]
```

| Column | Added by |
|---|---|
| `classification` | `ZhangGroundClassifier`, `PmfGroundClassifier`, `AxelssonGroundClassifier`, `NoiseClassifier` |
| `height_above_ground` | `HeightAboveGround`, `HeightAboveTerrain` |
| `tree_id` | `TreeSegmenter` |
| `cloud_distance` | `CloudDistance` |
| `cluster_id` | `Dbscan`, `ConnectedComponents` |
| `normal_x`, `normal_y`, `normal_z` | `Normals` |
| `linearity`, `planarity`, `sphericity` | `EigenFeatures` |

## Classifiers

A `Classifier` gives each point an ASPRS class code. `PointCloud.classify_ground` picks a ground filter by the name of
its method: `zhang`, `pmf` or `axelsson`.

```mermaid
%%{init: {"themeVariables": {"lineColor": "#8c8c8c", "signalColor": "#8c8c8c", "transitionColor": "#8c8c8c", "relationColor": "#8c8c8c"}}}%%
classDiagram
    direction TB
    class Classifier {
        <<abstract>>
        +classify(records) ndarray*
    }
    class GroundClassifier {
        +GROUND int$
        +NON_GROUND int$
        +parse(method, ...) GroundClassifier$
    }
    class ZhangGroundClassifier {
        <<frozen dataclass>>
        +cell_size float
        +window_cells int
        +slope_threshold float
    }
    class PmfGroundClassifier {
        <<frozen dataclass>>
        +cell_size float
        +max_window float
        +slope float
        +initial_distance float
        +max_distance float
        +windows tuple[int, ...]
    }
    class AxelssonGroundClassifier {
        <<frozen dataclass>>
        +seed_size float
        +resolution float
        +max_distance float
        +max_angle float
        +tolerance float
    }
    class NoiseClassifier {
        <<frozen dataclass>>
        +NOISE int$
        +UNCLASSIFIED int$
        +selector Selector
    }
    class Annotator
    class Selector
    class GridGeometry
    class SpatialIndex
    NoiseClassifier o-- Selector : labels what it chooses
    ZhangGroundClassifier ..> GridGeometry : lowest point per cell
    AxelssonGroundClassifier ..> SpatialIndex : nearest known ground
    Annotator <|-- Classifier
    Classifier <|-- GroundClassifier
    GroundClassifier <|-- ZhangGroundClassifier
    GroundClassifier <|-- PmfGroundClassifier
    GroundClassifier <|-- AxelssonGroundClassifier
    Classifier <|-- NoiseClassifier
```

## Heights, distances, shapes and clusters

```mermaid
%%{init: {"themeVariables": {"lineColor": "#8c8c8c", "signalColor": "#8c8c8c", "transitionColor": "#8c8c8c", "relationColor": "#8c8c8c"}}}%%
classDiagram
    direction LR
    class HeightAboveGround {
        <<frozen dataclass>>
        +method str
    }
    class HeightAboveTerrain {
        <<frozen dataclass>>
        +terrain Surface
    }
    class CloudDistance {
        <<frozen dataclass>>
        +reference PointRecords
    }
    class _LocalShape {
        <<frozen dataclass>>
        +k int
        +radius float or None
    }
    class Normals {
        <<frozen dataclass>>
    }
    class EigenFeatures {
        <<frozen dataclass>>
    }
    class Dbscan {
        <<frozen dataclass>>
        +radius float
        +min_points int
    }
    class ConnectedComponents {
        <<frozen dataclass>>
        +radius float
    }
    class Annotator
    class Interpolator
    class Surface
    class PointRecords
    class SpatialIndex
    HeightAboveGround ..> Interpolator : through the ground points
    HeightAboveTerrain o-- Surface : a terrain made before
    CloudDistance o-- PointRecords : the other cloud
    _LocalShape ..> SpatialIndex : asks for neighbours
    ConnectedComponents ..> Dbscan : the same, with one point enough
    Annotator <|-- HeightAboveGround
    Annotator <|-- HeightAboveTerrain
    Annotator <|-- CloudDistance
    Annotator <|-- _LocalShape
    _LocalShape <|-- Normals
    _LocalShape <|-- EigenFeatures
    Annotator <|-- Dbscan
    Annotator <|-- ConnectedComponents
```

## Trees

`TreeDetector` is no annotator: it finds the tops on a canopy raster. `TreeSegmenter` grids the canopy, has the tops
found, and grows a crown down from each.

```mermaid
%%{init: {"themeVariables": {"lineColor": "#8c8c8c", "signalColor": "#8c8c8c", "transitionColor": "#8c8c8c", "relationColor": "#8c8c8c"}}}%%
classDiagram
    direction TB
    class TreeSegmenter {
        <<frozen dataclass>>
        +cell_size float
        +min_height float
        +max_radius float
        +top_spacing float or None
        +dimension str
    }
    class TreeDetector {
        <<frozen dataclass>>
        +min_height float
        +radius_fn Callable or None
        +radius(height) float
        +detect(surface) TreeTops
    }
    class TreeTops {
        <<named tuple>>
        +row ndarray
        +col ndarray
        +height ndarray
        +x ndarray
        +y ndarray
        +crs CRS or None
    }
    class Annotator
    class Gridder
    class Surface
    TreeSegmenter ..> Gridder : makes the canopy raster with
    TreeSegmenter ..> TreeDetector : has the tops found by
    TreeDetector ..> Surface : searches
    TreeDetector ..> TreeTops : gives
    Annotator <|-- TreeSegmenter
```
