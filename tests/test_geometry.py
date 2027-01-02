"""The spatial value objects in `pointclouds.geometry`."""

from __future__ import annotations

import itertools

import numpy as np
import pytest

from pointclouds.geometry import BBox, GridGeometry, Mesh, Surface


class TestBBoxConstruction:
    """A box is validated once, when it is built."""

    def test_corners_are_stored_as_floats(self):
        """Integer corners are normalised, so a box compares equal whatever numeric type built it."""
        box = BBox(0, 1, 2, 3)

        assert tuple(box) == (0.0, 1.0, 2.0, 3.0)
        assert all(isinstance(value, float) for value in box)
        assert box == BBox(0.0, 1.0, 2.0, 3.0)

    def test_a_box_is_immutable_and_hashable(self):
        """It is a value: it cannot be edited and can key a dict."""
        box = BBox(0, 0, 1, 1)

        with pytest.raises(AttributeError):
            box.xmin = 5.0
        assert {box: "tile"}[BBox(0, 0, 1, 1)] == "tile"

    def test_a_degenerate_box_is_allowed(self):
        """Zero width or height is a point or line query, not an error."""
        box = BBox(3, 4, 3, 4)

        assert (box.width, box.height) == (0.0, 0.0)

    @pytest.mark.parametrize("position", range(4))
    def test_a_nan_corner_is_refused(self, position):
        """NaN is rejected in any position; it would otherwise pass an inversion test and match no point."""
        corners = [0.0, 0.0, 1.0, 1.0]
        corners[position] = float("nan")

        with pytest.raises(ValueError, match="must not be NaN"):
            BBox(*corners)

    def test_an_infinite_edge_leaves_that_side_open(self):
        """Infinity is a real bound: a box can be open on one side, or on all four."""
        x, y = np.array([-1e9, 0.0, 1e9]), np.zeros(3)

        assert BBox(0, -np.inf, np.inf, np.inf).contains(x, y).tolist() == [False, True, True]
        assert BBox(-np.inf, -np.inf, np.inf, np.inf).contains(x, y).all()

    @pytest.mark.parametrize("corners", [(2, 0, 1, 1), (0, 2, 1, 1), (2, 2, 1, 1)])
    def test_an_inverted_box_is_refused(self, corners):
        """A minimum above its maximum, on either axis."""
        with pytest.raises(ValueError, match="bbox is inverted"):
            BBox(*corners)

    def test_width_and_height(self):
        """The extents along each axis."""
        box = BBox(1, 2, 11, 7)

        assert (box.width, box.height) == (10.0, 5.0)


class TestBBoxOf:
    """Coercing what a caller passed."""

    def test_a_bbox_passes_through_unchanged(self):
        """No copy is made of a box that is already one."""
        box = BBox(0, 0, 1, 1)

        assert BBox.of(box) is box

    @pytest.mark.parametrize("value", [(0, 0, 2, 1), [0, 0, 2, 1], np.array([0, 0, 2, 1])])
    def test_any_four_number_sequence_is_accepted(self, value):
        """A tuple, a list and an array all work."""
        assert BBox.of(value) == BBox(0, 0, 2, 1)

    @pytest.mark.parametrize("value", [(), (0, 0, 1), (0, 0, 1, 1, 1)])
    def test_the_wrong_number_of_values_is_refused(self, value):
        """Anything but four numbers is named in the error."""
        with pytest.raises(ValueError, match=rf"got {len(value)} value\(s\)"):
            BBox.of(value)

    @pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf")])
    def test_a_finite_box_can_be_required(self, bad):
        """A reader turns the box into file coordinates, so it asks for finite corners - of a `BBox` too."""
        with pytest.raises(ValueError, match="corners must be finite"):
            BBox.of((bad, 0, 1, 1) if bad < 0 or bad != bad else (0, 0, bad, 1), finite=True)
        with pytest.raises(ValueError, match="corners must be finite"):
            BBox.of(BBox(0, 0, np.inf, 1), finite=True)
        assert BBox.of((0, 0, 1, 1), finite=True) == BBox(0, 0, 1, 1)

    def test_a_malformed_sequence_goes_through_the_same_checks(self):
        """`of` validates exactly as the constructor does."""
        with pytest.raises(ValueError, match="bbox is inverted"):
            BBox.of((1, 0, 0, 1))


class TestBBoxContains:
    """The point-in-box mask."""

    def test_every_edge_is_inclusive(self):
        """Points on each edge and each corner are inside."""
        box = BBox(0, 0, 2, 1)
        x = np.array([0.0, 2.0, 1.0, 1.0, 0.0, 2.0])
        y = np.array([0.5, 0.5, 0.0, 1.0, 0.0, 1.0])

        assert box.contains(x, y).all()

    def test_points_outside_are_excluded(self):
        """A point beyond any one edge is out."""
        box = BBox(0, 0, 2, 1)
        x = np.array([-0.1, 2.1, 1.0, 1.0, 1.0])
        y = np.array([0.5, 0.5, -0.1, 1.1, 0.5])

        assert box.contains(x, y).tolist() == [False, False, False, False, True]

    def test_a_point_query_box_keeps_the_point(self):
        """A zero-area box still selects the point sitting on it."""
        assert BBox(3, 4, 3, 4).contains(np.array([3.0, 3.1]), np.array([4.0, 4.0])).tolist() == [True, False]

    def test_no_points_gives_an_empty_mask(self):
        """Empty input, empty output, boolean dtype."""
        mask = BBox(0, 0, 1, 1).contains(np.empty(0), np.empty(0))

        assert mask.shape == (0,)
        assert mask.dtype == bool

    def test_it_matches_an_explicit_comparison_on_random_points(self):
        """The mask is exactly the four comparisons, on points that include every edge value."""
        rng = np.random.default_rng(0)
        box = BBox(-3.0, 1.5, 4.0, 9.0)
        edges_x, edges_y = zip(*itertools.product((-3.0, 4.0, 0.0), (1.5, 9.0, 5.0)), strict=True)
        x = np.concatenate([rng.uniform(-10, 10, 200), edges_x])
        y = np.concatenate([rng.uniform(-10, 15, 200), edges_y])

        expected = (x >= -3.0) & (x <= 4.0) & (y >= 1.5) & (y <= 9.0)

        assert np.array_equal(box.contains(x, y), expected)


class TestBBoxIntersects:
    """Overlap between two boxes."""

    @pytest.mark.parametrize(
        ("other", "expected"),
        [
            ((0.5, 0.5, 1.5, 1.5), True),  # partial overlap
            ((0.2, 0.2, 0.8, 0.8), True),  # contained
            ((-1, -1, 2, 2), True),  # containing
            ((1, 0, 2, 1), True),  # shared edge
            ((1, 1, 2, 2), True),  # shared corner
            ((1.1, 0, 2, 1), False),  # gap in x
            ((0, 1.1, 1, 2), False),  # gap in y
            ((-2, -2, -1, -1), False),  # diagonal gap
        ],
    )
    def test_overlap(self, other, expected):
        """Touching counts as intersecting; a gap on either axis does not."""
        assert BBox(0, 0, 1, 1).intersects(other) is expected
        assert BBox.of(other).intersects(BBox(0, 0, 1, 1)) is expected

    def test_a_tuple_is_accepted(self):
        """The other box may be given as four numbers."""
        assert BBox(0, 0, 1, 1).intersects((0, 0, 1, 1))


class TestGridGeometryFromExtent:
    """Building a grid over an extent."""

    def test_whole_multiples_give_exact_counts(self):
        """An extent that is a whole number of cells has exactly that many."""
        grid = GridGeometry.from_extent((0, 0, 4, 3), cell_size=1.0)

        assert grid.shape == (3, 4)
        assert grid.ncells == 12

    def test_a_fractional_extent_is_rounded_up(self):
        """A partial cell at the east or south edge still gets a column or row."""
        grid = GridGeometry.from_extent((0, 0, 2.1, 0.5), cell_size=1.0)

        assert grid.shape == (1, 3)
        assert tuple(grid.extent) == (0.0, -0.5, 3.0, 0.5)

    def test_a_bbox_is_accepted_as_the_extent(self):
        """The extent may be a `BBox`."""
        assert GridGeometry.from_extent(BBox(0, 0, 2, 1), 1.0) == GridGeometry.from_extent((0, 0, 2, 1), 1.0)

    def test_the_origin_is_the_top_left_corner(self):
        """`xmin` and `ymax` anchor the grid."""
        grid = GridGeometry.from_extent((10, 20, 14, 26), cell_size=2.0)

        assert (grid.xmin, grid.ymax) == (10.0, 26.0)
        assert grid.transform == (10.0, 2.0, 0.0, 26.0, 0.0, -2.0)

    @pytest.mark.parametrize("cell_size", [0.0, -1.0])
    def test_a_non_positive_cell_size_is_refused(self, cell_size):
        """A cell must have a size."""
        with pytest.raises(ValueError, match="cell_size must be positive"):
            GridGeometry.from_extent((0, 0, 1, 1), cell_size=cell_size)

    @pytest.mark.parametrize("extent", [(0, 0, 0, 2), (0, 0, 2, 0), (2, 0, 1, 1)])
    def test_an_extent_without_area_is_refused(self, extent):
        """Zero width, zero height or an inverted extent has no cells."""
        with pytest.raises(ValueError, match="positive-area extent"):
            GridGeometry.from_extent(extent, cell_size=1.0)

    @pytest.mark.parametrize(
        ("extent", "shape"),
        [((0, 0, 0, 2), (2, 1)), ((0, 0, 2, 0), (1, 2)), ((5, 5, 5, 5), (1, 1))],
    )
    def test_a_degenerate_extent_gets_at_least_one_row_and_column(self, extent, shape):
        """With `allow_degenerate`, a strip or a single point still has a grid to bin into."""
        assert GridGeometry.from_extent(extent, cell_size=1.0, allow_degenerate=True).shape == shape


class TestGridGeometryIndexing:
    """Which cell a point is in, and where cells are."""

    def test_row_zero_is_the_north(self):
        """A point near `ymax` is in row 0; one near the south edge is in the last row."""
        grid = GridGeometry.from_extent((0, 0, 1, 3), cell_size=1.0)

        row, col = grid.cell_index(np.array([0.5, 0.5, 0.5]), np.array([2.5, 1.5, 0.5]))

        assert row.tolist() == [0, 1, 2]
        assert col.tolist() == [0, 0, 0]

    def test_edge_points_fold_into_the_last_cell(self):
        """The east and south edges are closed, so a point on them is not one index past the end."""
        grid = GridGeometry.from_extent((0, 0, 2, 2), cell_size=1.0)

        row, col = grid.cell_index(np.array([2.0, 2.0, 0.0]), np.array([0.0, 2.0, 0.0]))

        assert col.tolist() == [1, 1, 0]
        assert row.tolist() == [1, 0, 1]

    def test_points_outside_are_clamped_to_the_edge_cells(self):
        """The index never leaves the grid; masking outside points is the caller's job."""
        grid = GridGeometry.from_extent((0, 0, 2, 2), cell_size=1.0)

        row, col = grid.cell_index(np.array([-5.0, 9.0]), np.array([9.0, -5.0]))

        assert (row.tolist(), col.tolist()) == ([0, 1], [0, 1])

    def test_indices_are_int64(self):
        """The indices can address any grid."""
        row, col = GridGeometry.from_extent((0, 0, 1, 1), 1.0).cell_index(np.array([0.5]), np.array([0.5]))

        assert row.dtype == np.int64
        assert col.dtype == np.int64

    def test_centres_are_in_flat_row_major_order(self):
        """Entry `row * ncols + col` is the centre of that cell."""
        grid = GridGeometry.from_extent((0, 0, 3, 2), cell_size=1.0)

        x, y = grid.centres()

        assert x.tolist() == [0.5, 1.5, 2.5, 0.5, 1.5, 2.5]
        assert y.tolist() == [1.5, 1.5, 1.5, 0.5, 0.5, 0.5]

    def test_a_centre_indexes_back_to_its_own_cell(self):
        """`cell_index` of every centre returns the cell it is the centre of."""
        rng = np.random.default_rng(1)
        for _ in range(50):
            xmin, ymin = rng.uniform(-1e5, 1e5, 2)
            grid = GridGeometry.from_extent(
                (xmin, ymin, xmin + rng.uniform(1, 50), ymin + rng.uniform(1, 50)), cell_size=float(rng.uniform(0.3, 7))
            )

            row, col = grid.cell_index(*grid.centres())

            assert np.array_equal(row * grid.ncols + col, np.arange(grid.ncells))

    def test_cell_centre_matches_the_geotransform(self):
        """A centre computed from the grid equals one computed from its affine transform."""
        grid = GridGeometry.from_extent((155000.0, 463000.0, 155078.0, 463041.0), cell_size=3.0)
        row, col = np.divmod(np.arange(grid.ncells), grid.ncols)
        x0, dx, _, y0, _, dy = grid.transform

        x, y = grid.cell_centre(row, col)

        assert np.array_equal(x, x0 + (col + 0.5) * dx)
        assert np.array_equal(y, y0 + (row + 0.5) * dy)

    def test_the_extent_contains_every_centre(self):
        """The covered area holds all the cells."""
        grid = GridGeometry.from_extent((0, 0, 2.5, 1.2), cell_size=1.0)

        assert grid.extent.contains(*grid.centres()).all()


class TestGridGeometryFromTransform:
    """Recovering a grid from a geotransform and an array shape."""

    def test_a_grid_is_a_value(self):
        """Equal grids compare equal, and none can be edited in place."""
        grid = GridGeometry.from_extent((0, 0, 2, 1), cell_size=1.0)

        assert len({grid, GridGeometry(xmin=0.0, ymax=1.0, cell_size=1.0, ncols=2, nrows=1)}) == 1
        with pytest.raises(AttributeError):
            grid.ncols = 5

    def test_a_round_trip_recovers_the_grid(self):
        """`from_transform(grid.transform, grid.shape)` is the grid it came from."""
        grid = GridGeometry.from_extent((155000.0, 463000.0, 155009.0, 463004.0), cell_size=1.5)

        assert GridGeometry.from_transform(grid.transform, grid.shape) == grid

    @pytest.mark.parametrize(
        ("transform", "match"),
        [
            ((0.0, 1.0, 0.1, 5.0, 0.0, -1.0), "rotated or sheared"),
            ((0.0, 1.0, 0.0, 5.0, 0.2, -1.0), "rotated or sheared"),
            ((0.0, 1.0, 0.0, 5.0, 0.0, 1.0), "north-up square cells"),
            ((0.0, 2.0, 0.0, 5.0, 0.0, -1.0), "north-up square cells"),
            ((0.0, -1.0, 0.0, 5.0, 0.0, 1.0), "north-up square cells"),
            ((0.0, 0.0, 0.0, 5.0, 0.0, 0.0), "north-up square cells"),
        ],
    )
    def test_a_transform_this_grid_cannot_model_is_refused(self, transform, match):
        """A rotated, sheared, south-up or non-square raster is not a `GridGeometry`."""
        with pytest.raises(ValueError, match=match):
            GridGeometry.from_transform(transform, (2, 2))

    def test_the_transform_must_have_six_terms(self):
        """A geotransform is a 6-tuple."""
        with pytest.raises(ValueError, match="6 terms"):
            GridGeometry.from_transform((0.0, 1.0, 0.0, 5.0), (2, 2))


class TestSurface:
    """The gridded result: an array, its geotransform and its CRS."""

    @pytest.fixture
    def surface(self) -> Surface:
        """A 2 x 3 surface over (0, 0)-(3, 2) holding 0..5, row 0 northernmost."""
        array = np.arange(6.0).reshape(2, 3)
        return Surface(array, (0.0, 1.0, 0.0, 2.0, 0.0, -1.0), None)

    def test_it_is_a_three_tuple(self, surface):
        """It unpacks, indexes and type-checks exactly like the tuple `to_grid` used to return."""
        array, transform, crs = surface

        assert isinstance(surface, tuple)
        assert len(surface) == 3
        assert surface[0] is array is surface.array
        assert surface[1] == transform == surface.transform
        assert surface[2] is crs is None

    def test_geometry_is_derived_from_the_transform_and_shape(self, surface):
        """The grid behind the surface, without storing it twice."""
        assert surface.geometry == GridGeometry(xmin=0.0, ymax=2.0, cell_size=1.0, ncols=3, nrows=2)

    def test_sample_returns_the_cell_under_each_point(self, surface):
        """Each point reads the value of the cell that covers it."""
        values = surface.sample(np.array([0.5, 2.5, 1.5]), np.array([1.5, 1.5, 0.5]))

        assert values.tolist() == [0.0, 2.0, 4.0]

    def test_sample_outside_the_surface_is_nan(self, surface):
        """A point beyond the covered area has no cell, so it reads NaN, not the nearest edge cell."""
        values = surface.sample(np.array([-0.1, 1.5, 3.5]), np.array([1.0, 5.0, 1.0]))

        assert np.isnan(values).all()

    def test_sample_on_the_far_edges_reads_the_last_cells(self, surface):
        """The east and south edges are closed, as in gridding."""
        values = surface.sample(np.array([3.0, 0.0]), np.array([2.0, 0.0]))

        assert values.tolist() == [2.0, 3.0]

    def test_sample_is_always_float64(self):
        """An integer surface still samples to floats, so NaN can mark the outside."""
        surface = Surface(np.array([[1, 2]], dtype=np.int32), (0.0, 1.0, 0.0, 1.0, 0.0, -1.0), None)

        values = surface.sample(np.array([0.5, 9.0]), np.array([0.5, 0.5]))

        assert values.dtype == np.float64
        assert values[0] == 1.0
        assert np.isnan(values[1])

    def test_sampling_the_centres_returns_the_array(self, surface):
        """Sampling at every cell centre reproduces the array, flattened row by row."""
        assert surface.sample(*surface.geometry.centres()).tolist() == surface.array.ravel().tolist()


class TestMesh:
    """The triangulated result: vertices, faces and a CRS."""

    def test_it_is_a_three_tuple_with_named_fields(self):
        """Vertices, faces and CRS, in that order."""
        vertices = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 2.0], [0.0, 1.0, 3.0]])
        faces = np.array([[0, 1, 2]])

        mesh = Mesh(vertices, faces, None)

        assert isinstance(mesh, tuple)
        assert mesh.vertices is vertices
        assert mesh.faces is faces
        assert mesh.crs is None
