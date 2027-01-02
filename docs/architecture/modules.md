---
hide:
  - toc
---

# Modules

Which module imports which. The arrows are the real imports of the code; one that follows from two others is left out,
and a dashed one is an import made only when a method is called.

## Between the parts

`io/`, `ops/` and `classify/` are packages and stand here as one box each.

```mermaid
flowchart TB
    subgraph l4 ["Layer 4: bridge"]
        convert
    end
    subgraph l3 ["Layer 3: facade"]
        catalog
        points
    end
    subgraph l2 ["Layer 2: work"]
        io["io/"]
        classify["classify/"]
        ops["ops/"]
    end
    subgraph l1 ["Layer 1: points"]
        records
        index
        geometry
    end
    subgraph l0 ["Layer 0: ground"]
        schema
        errors
        crs["_crs"]
        registry["_registry"]
    end
    convert ~~~ catalog
    catalog --> points
    classify --> ops
    convert --> errors
    io --> registry
    io --> records
    ops --> registry
    ops --> records
    points --> classify
    points -. when called .-> convert
    points --> io
    records --> crs
    records --> geometry
    records --> index
    records --> schema
    schema --> errors
```

- `convert` is the only module that imports `pyramids`, and `points` imports `convert` only when a converter is called.
- `ops/` and `classify/` do not know `io/`: nothing that works on points can depend on where they came from.
- `index` and `geometry` know nothing of point clouds. They take and give plain arrays.

## Inside `io/`

`base` holds the interfaces and the registry. The others are the formats, except `remote`, which opens an address, and
`octree`, which spreads points over the nodes of a COPC file. `splat` has both containers for splats.

```mermaid
flowchart TB
    io_base["base<br/>interfaces, registry"]
    io_remote["remote<br/>addresses"]
    io_octree["octree"]
    io_las["las"]
    io_copc["copc"]
    io_ept["ept"]
    io_ply["ply"]
    io_splat["splat"]
    io_pcd["pcd"]
    io_text["text"]
    io_base --> io_remote
    io_copc --> io_las
    io_copc --> io_octree
    io_ept --> io_las
    io_las --> io_base
    io_pcd --> io_base
    io_ply --> io_base
    io_splat --> io_ply
    io_text --> io_base
```

`copc` and `ept` build on `las` because a COPC file is a LAZ file, and both store coordinates the way LAS does. `splat`
builds on `ply` because one of the two splat formats is a PLY file.

## Inside `ops/`

```mermaid
flowchart LR
    ops_base["base<br/>Operation and its families"]
    ops_filter["filter<br/>by attribute"]
    ops_clip["clip<br/>by region"]
    ops_decimate["decimate<br/>thinning"]
    ops_outliers["outliers"]
    ops_reproject["reproject"]
    ops_affine["affine"]
    ops_pipeline["pipeline"]
    ops_windows["windows<br/>which points count"]
    ops_aggregate["aggregate<br/>how they become one value"]
    ops_grid["grid"]
    ops_summary["summary"]
    ops_triangulate["triangulate"]
    ops_boundary["boundary"]
    ops_affine --> ops_base
    ops_aggregate --> ops_windows
    ops_boundary --> ops_triangulate
    ops_clip --> ops_base
    ops_decimate --> ops_aggregate
    ops_filter --> ops_clip
    ops_grid --> ops_aggregate
    ops_outliers --> ops_base
    ops_pipeline --> ops_base
    ops_reproject --> ops_base
    ops_summary --> ops_aggregate
    ops_windows --> ops_base
```

## Inside `classify/`

What a classifier needs from `ops/` is drawn too.

```mermaid
flowchart LR
    subgraph c ["classify/"]
        classify_base["base"]
        classify_ground["ground"]
        classify_noise["noise"]
        classify_height["height"]
        classify_distance["distance"]
        classify_features["features"]
        classify_clusters["clusters"]
        classify_trees["trees"]
    end
    subgraph o ["ops/"]
        ops_base["base"]
        ops_aggregate["aggregate"]
        ops_grid["grid"]
    end
    classify_base --> ops_base
    classify_clusters --> ops_base
    classify_distance --> ops_base
    classify_features --> ops_base
    classify_ground --> classify_base
    classify_height --> classify_ground
    classify_height --> ops_aggregate
    classify_noise --> classify_base
    classify_trees --> ops_aggregate
    classify_trees --> ops_base
    classify_trees --> ops_grid
```

## Where the libraries come in

Each of these libraries is known to a few modules only. A dashed arrow is an import made when it is needed, so that the
package loads without it.

```mermaid
flowchart LR
    las["io.las"] --> laspy
    copc["io.copc"] --> laspy
    ept["io.ept"] --> laspy
    copc --> lazrs
    index --> scipy
    triangulate["ops.triangulate"] --> scipy
    aggregate["ops.aggregate"] -.-> scipy
    classifiers["classify.ground<br/>classify.clusters<br/>classify.trees"] -.-> scipy
    remote["io.remote"] -. "cloud" .-> fsspec
    ept -. "zstd" .-> zstandard
    records -. "pandas" .-> pandas
    convert -. "gis" .-> pyramids
```

`numpy` and `pyproj` are not drawn, because many modules use them: an array is one of NumPy, and a CRS a `pyproj.CRS`.
`_crs` has the helper that makes a CRS of a code, a name or a WKT.
