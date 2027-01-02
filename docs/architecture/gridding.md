---
hide:
  - toc
---

# Gridding

From points to a raster. Three choices are made apart from each other, and each can be replaced: which points count for
a cell, how they become one value, and which column is used.

```mermaid
flowchart TB
    records[["PointRecords"]] --> column["The column<br/>dimension='z'"]
    records --> window
    geometry["GridGeometry<br/>cells and their centres"] --> window["CellWindow<br/>which points count for a cell"]
    column --> aggregator
    window -- "Contributions" --> aggregator["Aggregator<br/>how they become one value"]
    aggregator --> surface["Surface<br/>array, transform, CRS"]
```

## Gridder and windows

```mermaid
%%{init: {"themeVariables": {"lineColor": "#8c8c8c", "signalColor": "#8c8c8c", "transitionColor": "#8c8c8c", "relationColor": "#8c8c8c"}}}%%
classDiagram
    direction TB
    class Gridder {
        <<frozen dataclass>>
        +aggregator Aggregator
        +window CellWindow
        +nodata float
        +dimension str
        +parse(aggregate, mode, radius, ...) Gridder$
        +grid(records, geometry) Surface
        +grid_chunks(chunks, geometry) Surface
    }
    class CellWindow {
        <<abstract>>
        +parse(mode, radius) CellWindow$
        +contributions(records, values, grid) Contributions*
    }
    class BinWindow {
        <<frozen dataclass>>
    }
    class RadiusWindow {
        <<frozen dataclass>>
        +radius float or None
    }
    class Contributions {
        <<named tuple>>
        +group ndarray
        +values ndarray
        +distance ndarray or None
    }
    class Aggregator
    class GridGeometry
    class Surface
    Gridder o-- Aggregator
    Gridder o-- CellWindow
    Gridder ..> GridGeometry : takes
    Gridder ..> Surface : gives
    CellWindow ..> Contributions : gives
    CellWindow <|-- BinWindow
    CellWindow <|-- RadiusWindow
```

`BinWindow` gives each point to the cell it lies in. `RadiusWindow` gives a cell every point within a distance of its
centre, so a point can count more than once.

## Aggregates

`to_grid(aggregate="max")` finds the class by its name; an object works as well.

```mermaid
%%{init: {"themeVariables": {"lineColor": "#8c8c8c", "signalColor": "#8c8c8c", "transitionColor": "#8c8c8c", "relationColor": "#8c8c8c"}}}%%
classDiagram
    direction TB
    class Aggregator {
        <<abstract>>
        +parse(aggregate, ...) Aggregator$
        +fill(records, values, grid, ...) ndarray*
    }
    class Reducer {
        <<abstract>>
        +reduce(contributions, ngroups, nodata) ndarray*
    }
    class MergeableReducer {
        <<abstract>>
        +partial(contributions, ngroups) State*
        +combine(first, second) State*
        +finalize(state, nodata) ndarray*
    }
    class Count {
        <<frozen dataclass>>
    }
    class Mean {
        <<frozen dataclass>>
    }
    class _Extreme
    class Min {
        <<frozen dataclass>>
    }
    class Max {
        <<frozen dataclass>>
    }
    class Idw {
        <<frozen dataclass>>
    }
    class Stdev {
        <<frozen dataclass>>
    }
    class Percentile {
        <<frozen dataclass>>
        +q float
    }
    class Contributions
    Reducer ..> Contributions : reduces
    Aggregator <|-- Reducer
    Reducer <|-- MergeableReducer
    MergeableReducer <|-- Count
    MergeableReducer <|-- Mean
    MergeableReducer <|-- _Extreme
    _Extreme <|-- Min
    _Extreme <|-- Max
    MergeableReducer <|-- Idw
    Reducer <|-- Stdev
    Reducer <|-- Percentile
```

```mermaid
%%{init: {"themeVariables": {"lineColor": "#8c8c8c", "signalColor": "#8c8c8c", "transitionColor": "#8c8c8c", "relationColor": "#8c8c8c"}}}%%
classDiagram
    direction TB
    class Interpolator {
        <<abstract>>
        +sample(points, values, targets, ...) ndarray*
    }
    class Nearest {
        <<frozen dataclass>>
    }
    class Tin {
        <<frozen dataclass>>
    }
    class Rbf {
        <<frozen dataclass>>
        +kernel str
        +smoothing float
    }
    class Aggregator
    Aggregator <|-- Interpolator
    Interpolator <|-- Nearest
    Interpolator <|-- Tin
    Interpolator <|-- Rbf
```

| Base class | How it works | Names |
|---|---|---|
| `MergeableReducer` | keeps a partial result that can be added to, so it works chunk by chunk | `count`, `mean`, `min`, `max`, `idw` |
| `Reducer` | needs all values of a cell at once | `stdev`, `median`, `p95` and other percentiles |
| `Interpolator` | fits a surface to all points and reads it at the cell centres | `nn`, `tin`, `rbf` |

Reducing chunk by chunk, which is how `Catalog.to_grid` makes one raster of many files:

```mermaid
%%{init: {"themeVariables": {"lineColor": "#8c8c8c", "signalColor": "#8c8c8c", "transitionColor": "#8c8c8c", "relationColor": "#8c8c8c"}}}%%
stateDiagram-v2
    direction LR
    state "Partial result" as Partial
    [*] --> Partial : partial of no points
    Partial --> Partial : combine with the partial of the next chunk
    Partial --> Values : finalize
    Values --> [*]
```
