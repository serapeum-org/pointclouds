# Changelog

## 0.4.0 (2026-12-28)

### Feat

- **io**: read and write Gaussian splat files (.splat, 3DGS .ply) (#35)

## 0.3.0 (2026-12-13)

### Feat

- **convert**: add the [gis] bridge to_dataset and to_feature_collection (#28)
- take over ground classification, tree detection and median/nn/tin/rbf gridding from digital-rivers (#27)

## 0.2.1 (2026-11-12)

## 0.2.0 (2026-11-01)

### BREAKING CHANGE

- PointCloud.__init__ no longer takes intensity,
classification or return_number as positional/named parameters and crs
is keyword-only. Pass every per-point attrib
(PointCloud(x, y, z, crs=..., classification=...)); a positional 4th
argument now raises TypeError instead of bin

### Feat

- **io**: complete the LAS/LAZ reader — full attribute table, streaming, write round-trip (#20)

## 0.1.0 (2026-10-26)

- PointCloud is no longer a dataclass, so it no longer
has a generated __eq__ and two clouds compare by identity. The
generated __eq__ already raised "truth value of an array is ambiguous"
on any cloud with array fields, so no working comparison is lost.

### Feat

- **io**: add COPC and EPT spatially-indexed windowed reads (#13)
- **ops**: add filter, decimate, clip, merge and to_grid to PointCloud (#12)
- **points**: add to_crs for pyproj reprojection (#11)
- **io**: read LAS/LAZ header-first into PointCloud (#8)
