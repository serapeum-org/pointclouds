---
hide:
  - toc
---

# Data model

The objects that carry data. None of them opens a file or knows an operation.

## The point table

`PointRecords` is the centre of the package. It keeps the coordinates, every attribute and the CRS in step, and a method
that changes something returns a new table. `Schema` says which names there are and which type each has: `STANDARD` has
the dimensions of LAS, `SPLAT` those of a Gaussian splat. Any other name is an extra dimension and keeps its own type.

```mermaid
%%{init: {"themeVariables": {"lineColor": "#8c8c8c", "signalColor": "#8c8c8c", "transitionColor": "#8c8c8c", "relationColor": "#8c8c8c"}}}%%
classDiagram
    direction TB
    class PointRecords {
        +x ndarray
        +y ndarray
        +z ndarray
        +crs CRS or None
        +attributes Mapping[str, ndarray]
        +names tuple[str, ...]
        +bounds BBox
        +column(name) ndarray
        +get(name) ndarray
        +take(selector) PointRecords
        +select(names) PointRecords
        +with_columns(...) PointRecords
        +with_results(columns) PointRecords
        +with_coordinates(x, y, z, ...) PointRecords
        +copy() PointRecords
        +detached_from(source) PointRecords
        +chunks(size) Iterator[PointRecords]
        +concatenate(parts) PointRecords$
        +stack(names) ndarray
        +with_crs(crs) PointRecords
        +require_finite(axes)
        +lowest_at_each_place() ndarray
        +index(dims) SpatialIndex
        +from_laspy(source, names, extras, ...) PointRecords$
        +from_mapping(arrays, crs, cast) PointRecords$
        +to_structured() ndarray
        +from_structured(array, crs) PointRecords$
        +to_columns() dict[str, ndarray]
        +from_columns(columns, crs) PointRecords$
        +to_pandas() DataFrame
        +from_pandas(frame, crs) PointRecords$
        +as_dict(names) dict[str, ndarray]
    }
    class SpatialIndex {
        +dims int
        +coordinates ndarray
        +nearest(targets, k) tuple[ndarray, ndarray]
        +within(targets, radius) ndarray
        +crowding(radius) ndarray
        +pairs(radius) ndarray
        +neighbours(k) tuple[ndarray, ndarray]
    }
    class Schema {
        +names tuple[str, ...]
        +register(dimension)
        +resolve(names) tuple[str, ...]
        +cast(name, values) ndarray
        +fit(name, values) ndarray
        +empty(name) ndarray
        +order(names) list[str]
        +from_external(name) str or None
    }
    class Dimension {
        <<frozen dataclass>>
        +name str
        +dtype dtype
        +width int
        +averages bool
    }
    class BBox
    Schema *-- Dimension : lists many
    PointRecords o-- SpatialIndex : keeps one in 2-D and one in 3-D
    PointRecords ..> BBox : gives its extent as
```

`STANDARD` has a type for each of its names. A column you give to `PointCloud` is cast to it. One that comes from a file
or an operation keeps its own type when that one cannot hold its values, such as an intensity of 0.5. The spatial index
is built the first time it is asked for, and again when the coordinates were changed in place.

## How the data hangs together

The same as entities: what there is one of, and what there are many of.

```mermaid
%%{init: {"themeVariables": {"lineColor": "#8c8c8c", "signalColor": "#8c8c8c", "transitionColor": "#8c8c8c", "relationColor": "#8c8c8c"}}}%%
erDiagram
    direction TB
    POINT_CLOUD ||--o| POINT_RECORDS : "holds, once loaded"
    POINT_RECORDS ||--|{ COLUMN : "has"
    DIMENSION |o--o{ COLUMN : "names and types"
    POINT_RECORDS }o--o| CRS : "is placed by"
    POINT_RECORDS ||--o{ SPATIAL_INDEX : "keeps"
    POINT_RECORDS {
        float64 x "N values"
        float64 y "N values"
        float64 z "N values"
    }
    COLUMN {
        string name "lower case"
        array values "N rows"
    }
    DIMENSION {
        string name
        dtype dtype
        int width "values per point"
    }
```

Where the points came from, and how they go back:

```mermaid
%%{init: {"themeVariables": {"lineColor": "#8c8c8c", "signalColor": "#8c8c8c", "transitionColor": "#8c8c8c", "relationColor": "#8c8c8c"}}}%%
erDiagram
    direction TB
    CATALOG ||--o{ CATALOG_FILE : "lists"
    CATALOG_FILE ||--|| READER : "opens with"
    POINT_CLOUD |o--o| READER : "came from"
    READER ||--o| HEADER : "knows before reading"
    READER ||--o{ POINT_RECORDS : "gives, whole or in parts"
    READER ||--o| ENCODING : "says how it was stored"
    POINT_CLOUD }o--o| ENCODING : "is written back with"
    HEADER {
        int count
        tuple bounds
        crs crs
        tuple attributes
    }
    ENCODING {
        tuple scales "step of each axis"
        tuple offsets
    }
```

## Boxes, grids and results

Plain values that are passed around instead of loose tuples. `GridGeometry` knows which cell a point is in and where the
centre of a cell lies. `Surface` and `Mesh` still unpack like tuples.

```mermaid
%%{init: {"themeVariables": {"lineColor": "#8c8c8c", "signalColor": "#8c8c8c", "transitionColor": "#8c8c8c", "relationColor": "#8c8c8c"}}}%%
classDiagram
    direction TB
    class BBox {
        <<frozen dataclass>>
        +xmin float
        +ymin float
        +xmax float
        +ymax float
        +width float
        +height float
        +of(value, finite) BBox$
        +contains(x, y) ndarray
        +intersects(other) bool
    }
    class GridGeometry {
        <<frozen dataclass>>
        +xmin float
        +ymax float
        +cell_size float
        +ncols int
        +nrows int
        +ncells int
        +shape tuple[int, int]
        +transform tuple
        +extent BBox
        +from_extent(extent, cell_size, allow_degenerate) GridGeometry$
        +from_transform(transform, shape) GridGeometry$
        +cell_index(x, y) tuple[ndarray, ndarray]
        +cell_centre(row, col) tuple[ndarray, ndarray]
        +centres() tuple[ndarray, ndarray]
    }
    class Surface {
        <<named tuple>>
        +array ndarray
        +transform tuple
        +crs CRS or None
        +geometry GridGeometry
        +sample(x, y) ndarray
    }
    class Mesh {
        <<named tuple>>
        +vertices ndarray
        +faces ndarray
        +crs CRS or None
    }
    GridGeometry ..> BBox : made from and covers
    Surface ..> GridGeometry : is laid out on
```

## Errors

One `except PointCloudError` catches the four cases in the table below. Each is also the built-in error it used to be,
so older code that catches `KeyError` or `ValueError` still works. Other errors are not one of them: a bad argument,
such as a cell size of 0, raises a plain `ValueError`, a file that is not there a `FileNotFoundError`, and a damaged LAS
or LAZ file whatever the library that reads it raises.

```mermaid
%%{init: {"themeVariables": {"lineColor": "#8c8c8c", "signalColor": "#8c8c8c", "transitionColor": "#8c8c8c", "relationColor": "#8c8c8c"}}}%%
classDiagram
    direction LR
    class PointCloudError
    class UnknownDimensionError
    class MissingDimensionError
    class UnsupportedFormatError
    class MissingExtraError
    Exception <|-- PointCloudError
    PointCloudError <|-- UnknownDimensionError
    KeyError <|-- UnknownDimensionError
    PointCloudError <|-- MissingDimensionError
    ValueError <|-- MissingDimensionError
    PointCloudError <|-- UnsupportedFormatError
    ValueError <|-- UnsupportedFormatError
    PointCloudError <|-- MissingExtraError
    ModuleNotFoundError <|-- MissingExtraError
```

| Error | When |
|---|---|
| `UnknownDimensionError` | a name that is no dimension |
| `MissingDimensionError` | a dimension this cloud does not carry |
| `UnsupportedFormatError` | no format reads or writes the file |
| `MissingExtraError` | an optional library is not installed; the text says which extra to install |

## The registry of classes

`Registry` maps a name to a class. Three base classes hold one, and a subclass enters itself when it is defined, so
there is no list to keep up to date.

```mermaid
%%{init: {"themeVariables": {"lineColor": "#8c8c8c", "signalColor": "#8c8c8c", "transitionColor": "#8c8c8c", "relationColor": "#8c8c8c"}}}%%
classDiagram
    direction TB
    class Registry {
        +add(name, cls)
        +find(name) type[T] or None
    }
    class Operation
    class Aggregator
    class NodeCodec
    Operation ..> Registry : by kind
    Aggregator ..> Registry : by name
    NodeCodec ..> Registry : by EPT data type
```

File formats have a registry of their own, [`FormatRegistry`](formats.md#finding-a-format), because a format is found by
what a file looks like and not only by a name.
