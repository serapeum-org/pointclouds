---
hide:
  - toc
---

# What happens when

The parts at work. Each diagram follows one call from the top down.

## Opening a file

Only the header is read. The points follow when one of them is asked for.

```mermaid
%%{init: {"themeVariables": {"lineColor": "#8c8c8c", "signalColor": "#8c8c8c", "transitionColor": "#8c8c8c", "relationColor": "#8c8c8c"}}}%%
sequenceDiagram
    actor You
    participant PC as PointCloud
    participant F as FORMATS
    participant R as LasReader
    participant L as laspy
    You->>PC: read_file("survey.laz")
    PC->>F: reader_for(path)
    F-->>PC: LasReader(path)
    PC->>R: encoding, header
    R->>L: open, header only
    L-->>R: count, bounds, CRS, scales
    PC-->>You: a lazy cloud
    You->>PC: crs, count, bounds
    PC->>R: header
    R-->>You: answered without reading points
    You->>PC: x
    PC->>R: read()
    R->>L: read all points
    R-->>PC: PointRecords
    PC-->>You: the coordinates
```

A format without a header to read first, such as `.splat` or `.xyz`, is read at once.

## Reading a window

The box and the resolution are checked before anything is opened. Then the index says which parts to fetch.

```mermaid
%%{init: {"themeVariables": {"lineColor": "#8c8c8c", "signalColor": "#8c8c8c", "transitionColor": "#8c8c8c", "relationColor": "#8c8c8c"}}}%%
sequenceDiagram
    actor You
    participant PC as PointCloud
    participant W as Window
    participant F as FORMATS
    participant R as WindowedReader
    participant I as The index
    You->>PC: read_window(source, bbox, resolution)
    PC->>W: Window(bbox, ...)
    Note over W: refuses a<br/>bad box here
    PC->>F: reader_for(source,<br/>WindowedReader)
    F-->>PC: CopcReader<br/>or EptReader
    PC->>R: window(window)
    opt COPC
        R->>I: laspy queries<br/>the octree in the file
        I-->>R: points of the chunks<br/>that touch the box
    end
    opt EPT
        R->>I: _Hierarchy lists the<br/>nodes that touch the box
        loop each node
            R->>R: Store reads it,<br/>NodeCodec decodes it
        end
    end
    R->>R: cut exactly to the box
    R-->>PC: PointRecords
    PC-->>You: a loaded cloud
```

## Running an operation

`filter`, `clip`, `decimate` and `to_crs` all end up here.

```mermaid
%%{init: {"themeVariables": {"lineColor": "#8c8c8c", "signalColor": "#8c8c8c", "transitionColor": "#8c8c8c", "relationColor": "#8c8c8c"}}}%%
sequenceDiagram
    actor You
    participant PC as PointCloud
    participant O as Operation
    participant T as PointRecords
    participant E as Encoding
    You->>PC: filter(classification=2)
    PC->>PC: builds an AllOf<br/>of one AttributeIn
    PC->>O: apply(records)
    opt Selector
        O->>T: take(what select chose)
    end
    opt Annotator
        O->>T: with_results(what compute gave)
    end
    opt Transform or Resampler
        O->>T: a table with other coordinates
    end
    T-->>PC: a new table
    PC->>T: detached_from(old table)
    Note over T: shares no array<br/>with the old one
    opt the operation moves points
        PC->>E: after_moving(crs)
        E-->>PC: a step that suits<br/>the new coordinates
    end
    PC-->>You: a new cloud
```

## Writing a file

```mermaid
%%{init: {"themeVariables": {"lineColor": "#8c8c8c", "signalColor": "#8c8c8c", "transitionColor": "#8c8c8c", "relationColor": "#8c8c8c"}}}%%
sequenceDiagram
    actor You
    participant PC as PointCloud
    participant F as FORMATS
    participant W as LasWriter
    participant S as LasSink
    participant K as LasPacker
    participant U as Unfinished
    You->>PC: to_file("ground.laz")
    PC->>F: writer_for(path, records)
    F-->>PC: LasWriter
    PC->>W: write(records, path, encoding)
    W->>K: LasPacker(records, encoding)
    Note over K: point format,<br/>scales, offsets
    W->>S: LasSink(path, packer)
    S->>U: writes to<br/>ground.laz.part
    S->>K: pack(records)
    K-->>S: LAS points
    S->>U: finish()
    U-->>You: ground.laz,<br/>moved into place
```

`LasWriter.open` gives the sink itself, which takes as many tables as you like. Used in a `with` block it closes at the
end, and abandons the file when something fails, so there is never half a file under the final name:

```mermaid
%%{init: {"themeVariables": {"lineColor": "#8c8c8c", "signalColor": "#8c8c8c", "transitionColor": "#8c8c8c", "relationColor": "#8c8c8c"}}}%%
stateDiagram-v2
    state "Open: writing name.part" as Open
    state "Finished: moved to its name" as Finished
    state "Discarded: name.part removed" as Discarded
    [*] --> Open : LasWriter.open
    Open --> Open : write
    Open --> Finished : close
    Open --> Discarded : abandon
    Finished --> [*]
    Discarded --> [*]
```

## Making a raster

```mermaid
%%{init: {"themeVariables": {"lineColor": "#8c8c8c", "signalColor": "#8c8c8c", "transitionColor": "#8c8c8c", "relationColor": "#8c8c8c"}}}%%
sequenceDiagram
    actor You
    participant PC as PointCloud
    participant G as Gridder
    participant A as Aggregator
    participant W as CellWindow
    participant T as PointRecords
    You->>PC: to_grid(cell_size=1, aggregate="max")
    PC->>G: parse("max", mode, ...)
    G->>A: parse("max")<br/>finds Max
    G->>W: parse("bin")<br/>gives BinWindow
    PC->>G: grid(records, GridGeometry)
    G->>A: fill(records,<br/>values, grid, window)
    A->>W: contributions(<br/>records, values, grid)
    W->>T: x, y, and<br/>neighbours for a radius
    W-->>A: cell, value and<br/>distance of each point
    A-->>G: one value per cell
    G-->>You: Surface
```

With `to_dataset` the surface goes one step further, to `pyramids`. `convert` is the only module that goes there. It
also has `surface_to_dataset` and `mesh_to_dataset` for what is made already, and `to_feature_collection` and
`boundary_to_feature_collection` for points and outlines.

```mermaid
%%{init: {"themeVariables": {"lineColor": "#8c8c8c", "signalColor": "#8c8c8c", "transitionColor": "#8c8c8c", "relationColor": "#8c8c8c"}}}%%
sequenceDiagram
    actor You
    participant PC as PointCloud
    participant C as convert
    participant P as pyramids
    You->>PC: to_dataset(cell_size=1)
    PC->>C: imported now, and not before
    C->>P: import
    alt the gis extra is missing
        C-->>You: MissingExtraError, with what to install
    else
        C->>PC: to_grid(...)
        PC-->>C: Surface
        C->>P: Dataset.from_array(array, transform, CRS)
        P-->>You: Dataset
    end
```

## An operation over many files

`Catalog.apply` cuts the work by what the operation needs to see.

```mermaid
flowchart TB
    start["catalog.apply(operation)"] --> scope{"operation.scope"}
    scope -- "GLOBAL" --> refuse["Refused: it has to see everything.<br/>Use catalog.read().apply(...)"]
    scope -- "POINT" --> chunks["One file at a time:<br/>LAS and LAZ in chunks,<br/>COPC and EPT whole"]
    scope -- "LOCAL" --> size{"tile_size given?"}
    size -- "no" --> files["One file at a time, with a rim<br/>from the files around it"]
    size -- "yes" --> tiles["Squares of that size,<br/>each with a rim"]
    files --> own["Keep the points that are its own"]
    tiles --> own
    chunks --> parts
    own --> parts["Point tables, one after another"]
    parts --> file["to_file: into one Sink<br/>for LAS and LAZ"]
    parts --> joined["to_file of any other format:<br/>joined in memory first"]
    parts --> grid["to_grid: into one Surface"]
    parts --> you["or yours to loop over"]
```

The rim is as wide as the halo of the operation. Its points are there to be looked at, and are left out of the result,
so no point is given twice and none is judged without its neighbours.

With an executor, the parts are worked out elsewhere and still come back in order:

```mermaid
%%{init: {"themeVariables": {"lineColor": "#8c8c8c", "signalColor": "#8c8c8c", "transitionColor": "#8c8c8c", "relationColor": "#8c8c8c"}}}%%
sequenceDiagram
    actor You
    participant C as Catalog
    participant E as Executor
    participant P1 as Process 1
    participant P2 as Process 2
    participant S as Sink
    You->>C: to_file("ground.laz",<br/>operation, executor=pool)
    Note over C: refuses a pool that forks
    C->>E: submit the first parts
    par
        E->>P1: file 1: read, run,<br/>keep its own points
    and
        E->>P2: file 2: read, run,<br/>keep its own points
    end
    P1-->>C: table 1
    C->>S: write(table 1)
    P2-->>C: table 2
    C->>S: write(table 2)
    C->>S: close()
    S-->>You: the finished file
```

A process opens the files itself, so their points are not sent to it, and sends back what the operation made of them.
About as many parts are handed out at a time as there are processors, so finished ones do not pile up in memory.

## Saving a pipeline and running it again

```mermaid
%%{init: {"themeVariables": {"lineColor": "#8c8c8c", "signalColor": "#8c8c8c", "transitionColor": "#8c8c8c", "relationColor": "#8c8c8c"}}}%%
sequenceDiagram
    actor You
    participant P as Pipeline
    participant O as Operation
    participant R as Registry
    You->>P: to_json()
    loop each stage
        P->>O: to_spec()
        O-->>P: its kind and its settings
    end
    P-->>You: text
    You->>P: from_json(text)
    loop each spec
        P->>R: find(kind)
        opt not known yet
            R->>R: load the entry point of that name
        end
        R-->>P: the class
        P->>O: built from the settings
    end
    P-->>You: an equal pipeline
```

## Finding a format from another package

```mermaid
%%{init: {"themeVariables": {"lineColor": "#8c8c8c", "signalColor": "#8c8c8c", "transitionColor": "#8c8c8c", "relationColor": "#8c8c8c"}}}%%
sequenceDiagram
    actor You
    participant PC as PointCloud
    participant F as FORMATS
    participant E as Entry points
    participant X as Another package
    You->>PC: read_file("scan.e57")
    PC->>F: reader_for("scan.e57")
    F->>F: no format it knows fits
    F->>E: load_plugins(), once
    E->>X: load what it advertises
    X-->>F: Format("e57", suffixes, reader)
    F->>F: asks its formats again
    F-->>PC: the reader of the other package
    PC-->>You: a cloud
```
