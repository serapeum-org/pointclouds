---
hide:
  - toc
---

# File formats

Every format is a reader, and most also a writer, on the same interfaces. What a format can do is said by the class it
extends, so a caller can ask with `isinstance` instead of knowing the format.

## Reading

```mermaid
%%{init: {"themeVariables": {"lineColor": "#8c8c8c", "signalColor": "#8c8c8c", "transitionColor": "#8c8c8c", "relationColor": "#8c8c8c"}}}%%
classDiagram
    direction TB
    class Reader {
        <<abstract>>
        +remote bool$
        +source Any
        +header Header or None
        +encoding Encoding or None
        +reads(source) bool$
        #_read_header() Header or None
        +read(dimensions) PointRecords*
    }
    class WholeReader {
        <<abstract>>
        #_decode() PointRecords*
    }
    class ChunkedReader {
        <<abstract>>
        +iter_chunks(size, dimensions) Iterator[PointRecords]*
    }
    class WindowedReader {
        <<abstract>>
        +window(window) PointRecords
        #_check_level(level)
        #_fetch(window) PointRecords*
    }
    class Window {
        <<frozen dataclass>>
        +bbox BBox or None
        +resolution float or None
        +level int or range or None
        +dimensions tuple[str, ...] or None
        +standard tuple[str, ...]
    }
    class PointRecords
    Reader ..> PointRecords : gives
    WindowedReader ..> Window : takes
    Reader <|-- WholeReader
    Reader <|-- ChunkedReader
    Reader <|-- WindowedReader
```

What a reader knows before reading, and what it can read from besides a path:

```mermaid
%%{init: {"themeVariables": {"lineColor": "#8c8c8c", "signalColor": "#8c8c8c", "transitionColor": "#8c8c8c", "relationColor": "#8c8c8c"}}}%%
classDiagram
    direction TB
    class Header {
        <<protocol>>
        +count int
        +bounds tuple
        +crs CRS or None
        +dimensions tuple[str, ...]
        +attributes tuple[str, ...]
        +version str
    }
    class FileObject {
        <<protocol>>
        +read(size) bytes
        +seek(offset, whence) int
        +tell() int
    }
    class LasHeaderInfo
    class CopcHeaderInfo
    class EptInfo
    Header <|.. LasHeaderInfo
    LasHeaderInfo <|-- CopcHeaderInfo
    Header <|.. EptInfo
```

| Base class | The file | Formats |
|---|---|---|
| `WholeReader` | has to be read from start to end | splats, PLY, PCD, text |
| `ChunkedReader` | can be read a number of points at a time | LAS, LAZ |
| `WindowedReader` | has an index, so a box or a level can be read alone | COPC, EPT |

What a new reader writes is `_decode` for a `WholeReader`, `_fetch` for a `WindowedReader`, and `read` and `iter_chunks`
for a `ChunkedReader`. With `_read_header` it is known before it is read. The steps around the hooks, such as the exact
cut to the box, are written once in the base class. `FileObject` is anything with `read`, `seek` and `tell`.

## Writing

```mermaid
%%{init: {"themeVariables": {"lineColor": "#8c8c8c", "signalColor": "#8c8c8c", "transitionColor": "#8c8c8c", "relationColor": "#8c8c8c"}}}%%
classDiagram
    direction TB
    class Writer {
        <<abstract>>
        +options frozenset[str]$
        +writes(records) bool$
        +write(records, path, encoding, ...) Any*
    }
    class ChunkedWriter {
        <<abstract>>
        +open(path, template, encoding, ...) Sink*
    }
    class Sink {
        <<abstract>>
        +path Any
        +write(records)*
        +close() Any*
        +abandon()*
    }
    class Unfinished {
        +path Path
        +part
        +finish() Path
        +discard()
    }
    class Encoding {
        +after_moving(crs) Encoding or None
        +merged_with(other) Encoding or None
        +common(encodings) Encoding or None$
    }
    class PointRecords
    Writer ..> PointRecords : takes
    Writer ..> Encoding : follows
    ChunkedWriter ..> Sink : opens
    Writer <|-- ChunkedWriter
```

A `Sink` is an open file that takes one table after another. `Unfinished` writes beside the destination and moves the
file into place when it is whole, so a write that fails leaves an existing file as it was. Every writer but
`SplatWriter` goes through it. `Encoding` is how a file stored its points; a cloud carries it from the reader to the
writer.

## Finding a format

`FORMATS` is the one `FormatRegistry` of the package. A `Format` ties a name and its suffixes to a reader and a writer.

```mermaid
%%{init: {"themeVariables": {"lineColor": "#8c8c8c", "signalColor": "#8c8c8c", "transitionColor": "#8c8c8c", "relationColor": "#8c8c8c"}}}%%
classDiagram
    direction TB
    class FormatRegistry {
        +register(fmt)
        +load_plugins()
        +reader_for(source, needs) Any
        +open(source) Reader
        +writer_for(path, needs, records) Any
    }
    class Format {
        <<frozen dataclass>>
        +name str
        +suffixes frozenset[str]
        +reader type[Reader] or None
        +writer type[Writer] or None
        +claims Callable[[Any], bool] or None
        +suffix_of(source) str
        +recognises(source) bool
    }
    class Url {
        <<frozen dataclass>>
        +address str
        +name str
        +of(source) Url or None$
        +locate() tuple[Any, str]
        +open() Any
    }
    class Reader
    class Writer
    FormatRegistry o-- Format : many, asked in order
    Format o-- Reader : class
    Format o-- Writer : class
    FormatRegistry ..> Url : tells addresses from paths
```

Two formats can share a suffix: a COPC file is a `.laz` file, and a `.ply` file holds splats or plain points. The
registry looks at what is needed first, and into the file only when that leaves more than one.

```mermaid
flowchart TB
    ask["reader_for(source, needs)"] --> able
    able["Formats that recognise<br/>the source, and whose<br/>reader can do it"] --> many{"How many?"}
    many -- "one" --> take["Its reader"]
    many -- "several" --> look{"Which one says<br/>reads(source)?"}
    look -- "the first that does" --> take
    look -- "none" --> first["The first of them"]
    many -- "none" --> plugins{"Plug-ins<br/>loaded yet?"}
    plugins -- "no" --> load["Load the entry points<br/>pointclouds.formats"] --> able
    plugins -- "yes" --> refuse["UnsupportedFormatError,<br/>with what would work"]
```

`FORMATS.open(source)` asks the other way round: for windows first, then chunks, then the whole file, and so gives the
reader that can do the most.

## LAS and LAZ

```mermaid
%%{init: {"themeVariables": {"lineColor": "#8c8c8c", "signalColor": "#8c8c8c", "transitionColor": "#8c8c8c", "relationColor": "#8c8c8c"}}}%%
classDiagram
    direction TB
    class LasReader
    class LasWriter
    class LasSink
    class LasPacker {
        +attributes tuple
        +header LasHeader
        +pack(records) ScaleAwarePointRecord
    }
    class LasEncoding {
        <<frozen dataclass>>
        +DEFAULT tuple[float, float, float]$
        +DEGREES tuple[float, float, float]$
        +scales tuple[float, ...]
        +offsets tuple[float, ...] or None
        +default_for(crs) LasEncoding$
    }
    class LasHeaderInfo {
        <<frozen dataclass>>
        +count int
        +bounds tuple
        +crs CRS or None
        +dimensions tuple[str, ...]
        +version str
        +point_format int
        +attributes tuple[str, ...]
        +scales tuple[float, ...]
        +offsets tuple[float, ...]
        +from_laspy(header, ...) Self$
    }
    class ChunkedReader
    class ChunkedWriter
    class Sink
    class Encoding
    class Header
    class Unfinished
    Header <|.. LasHeaderInfo
    LasReader ..> LasHeaderInfo : fills
    LasReader ..> LasEncoding : gives
    LasWriter ..> LasSink : opens
    LasSink *-- LasPacker : turns tables into LAS points
    LasSink *-- Unfinished : writes to
    LasPacker ..> LasEncoding : stores coordinates by
    ChunkedReader <|-- LasReader
    ChunkedWriter <|-- LasWriter
    Sink <|-- LasSink
    Encoding <|-- LasEncoding
```

## COPC

A LAZ file whose points are ordered by the nodes of an octree, with an index. The reader goes through laspy. The writer
spreads the points itself, since laspy does not write COPC.

```mermaid
%%{init: {"themeVariables": {"lineColor": "#8c8c8c", "signalColor": "#8c8c8c", "transitionColor": "#8c8c8c", "relationColor": "#8c8c8c"}}}%%
classDiagram
    direction TB
    class CopcReader
    class CopcWriter
    class CopcHeaderInfo {
        <<frozen dataclass>>
        +spacing float
    }
    class Octree {
        <<frozen dataclass>>
        +CELLS int$
        +FEW int$
        +low tuple[float, float, float]
        +side float
        +depth int
        +spacing float
        +halfsize float
        +middle tuple[float, float, float]
        +around(places, step) Octree$
        +nodes(places) Iterator[OctreeNode]
    }
    class OctreeNode {
        <<frozen dataclass>>
        +key tuple[int, int, int, int]
        +points ndarray
    }
    class WindowedReader
    class Writer
    class LasHeaderInfo
    class LasPacker
    class LasEncoding
    class Unfinished
    class Url
    CopcReader ..> CopcHeaderInfo : fills
    CopcReader ..> LasEncoding : gives
    CopcReader ..> Url : opens an address with
    CopcWriter ..> LasPacker : as the LAS writer does
    CopcWriter ..> Octree : orders the points by
    CopcWriter ..> Unfinished : writes to
    Octree ..> OctreeNode : gives one after another
    WindowedReader <|-- CopcReader
    Writer <|-- CopcWriter
    LasHeaderInfo <|-- CopcHeaderInfo
```

## EPT

An octree as a folder of files. `Store` says where the folder is, `_Hierarchy` which nodes there are, and `NodeCodec`
how the bytes of a node become points.

```mermaid
%%{init: {"themeVariables": {"lineColor": "#8c8c8c", "signalColor": "#8c8c8c", "transitionColor": "#8c8c8c", "relationColor": "#8c8c8c"}}}%%
classDiagram
    direction TB
    class EptReader
    class EptInfo {
        <<frozen dataclass>>
        +count int
        +bounds tuple
        +crs CRS or None
        +dimensions tuple[str, ...]
        +version str
        +span int
        +data_type str
        +attributes tuple[str, ...]
        +from_manifest(manifest) Self$
    }
    class Store {
        <<abstract>>
        +of(source) Store$
        +read_bytes(relative) bytes*
        +exists(relative) bool*
        +read_json(relative) dict[str, Any]
    }
    class LocalStore
    class RemoteStore
    class _Hierarchy {
        +count(key) int
        +nodes(root, bbox, max_depth) list[str]
    }
    class _Cube {
        <<frozen dataclass>>
        +mins ndarray
        +maxs ndarray
        +child(dx, dy, dz) _Cube
        +overlaps_xy(bbox) bool
    }
    class NodeCodec
    class WindowedReader
    class Url
    EptReader *-- Store : reads files from
    EptReader ..> EptInfo : fills
    EptReader ..> _Hierarchy : asks which nodes
    EptReader ..> NodeCodec : decodes with
    _Hierarchy o-- Store
    _Hierarchy ..> _Cube : compares with the box
    Store ..> Url : tells an address from a path
    WindowedReader <|-- EptReader
    Store <|-- LocalStore
    Store <|-- RemoteStore
```

Each node encoding is one codec, found by the data type in the manifest:

```mermaid
%%{init: {"themeVariables": {"lineColor": "#8c8c8c", "signalColor": "#8c8c8c", "transitionColor": "#8c8c8c", "relationColor": "#8c8c8c"}}}%%
classDiagram
    direction TB
    class NodeCodec {
        <<abstract>>
        +extension str$
        +self_describing bool$
        +schema _Schema
        +of(data_type, schema) NodeCodec$
        +decode(data, window, crs) PointRecords*
    }
    class LaszipCodec
    class BinaryCodec {
        +dtype dtype
    }
    class ZstandardCodec
    class PointRecords
    NodeCodec ..> PointRecords : decodes into
    NodeCodec <|-- LaszipCodec
    NodeCodec <|-- BinaryCodec
    BinaryCodec <|-- ZstandardCodec
```

Which nodes are read:

```mermaid
flowchart TB
    start(["The root node, 0-0-0-0"]) --> next{"A node waiting?"}
    next -- "no" --> done(["Read and decode the chosen nodes,<br/>then cut exactly to the box"])
    next -- "yes" --> box{"Does its cube<br/>touch the box?"}
    box -- "no" --> next
    box -- "yes" --> empty{"Does it hold points?"}
    empty -- "no" --> next
    empty -- "count is -1" --> page["Load the next page<br/>of the hierarchy"] --> empty
    empty -- "yes" --> choose["Choose it"] --> deep{"Deep enough for the<br/>resolution or level?"}
    deep -- "yes" --> next
    deep -- "no" --> children["Add its eight children"] --> next
```

## Gaussian splats

Two containers for the same seven arrays. `_SplatSetWriter` checks that a cloud has all of them, and each writer packs
them its own way.

```mermaid
%%{init: {"themeVariables": {"lineColor": "#8c8c8c", "signalColor": "#8c8c8c", "transitionColor": "#8c8c8c", "relationColor": "#8c8c8c"}}}%%
classDiagram
    direction TB
    class SplatReader {
        +RECORD dtype$
    }
    class GaussianPlyReader {
        +FIELDS tuple[str, ...]$
        +HARMONIC float$
    }
    class _SplatSetWriter {
        <<abstract>>
        #_encode(records, path) Path*
    }
    class SplatWriter
    class GaussianPlyWriter
    class WholeReader
    class Writer
    class PlyFile
    GaussianPlyReader ..> PlyFile : reads through
    GaussianPlyWriter ..> PlyFile : writes through
    SplatWriter ..> SplatReader : packs the same record
    GaussianPlyWriter ..> GaussianPlyReader : writes the same fields
    WholeReader <|-- SplatReader
    WholeReader <|-- GaussianPlyReader
    Writer <|-- _SplatSetWriter
    _SplatSetWriter <|-- SplatWriter
    _SplatSetWriter <|-- GaussianPlyWriter
```

One splat in a `.splat` file is 32 bytes:

```mermaid
%%{init: {"packet": {"showBits": false}, "themeVariables": {"packet": {"titleColor": "#8c8c8c"}}}}%%
packet-beta
    title One record of a .splat file, four bytes to a row
    0-31: "x (float32)"
    32-63: "y (float32)"
    64-95: "z (float32)"
    96-127: "scale x (float32)"
    128-159: "scale y (float32)"
    160-191: "scale z (float32)"
    192-199: "red (uint8)"
    200-207: "green (uint8)"
    208-215: "blue (uint8)"
    216-223: "opacity (uint8)"
    224-231: "rotation w (uint8)"
    232-239: "rotation x (uint8)"
    240-247: "rotation y (uint8)"
    248-255: "rotation z (uint8)"
```

## PLY, PCD and text

What other programs exchange points in. All three are read whole.

```mermaid
%%{init: {"themeVariables": {"lineColor": "#8c8c8c", "signalColor": "#8c8c8c", "transitionColor": "#8c8c8c", "relationColor": "#8c8c8c"}}}%%
classDiagram
    direction TB
    class PlyReader
    class PlyWriter
    class PlyFile {
        +path Path
        +comments tuple
        +encoding
        +elements
        +vertices() ndarray
        +write(path, points, comments) Path$
    }
    class PlyElement {
        <<frozen dataclass>>
        +count int
        +properties tuple[tuple[str, str], ...]
        +names tuple[str, ...]
        +dtype(order) dtype
    }
    class PcdReader
    class PcdWriter
    class TextReader
    class TextWriter
    class WholeReader
    class Writer
    PlyReader ..> PlyFile : reads through
    PlyWriter ..> PlyFile : writes through
    PlyFile *-- PlyElement : one or more
    WholeReader <|-- PlyReader
    Writer <|-- PlyWriter
    WholeReader <|-- PcdReader
    Writer <|-- PcdWriter
    WholeReader <|-- TextReader
    Writer <|-- TextWriter
```
