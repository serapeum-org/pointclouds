"""The spatial value objects in `pointclouds.geometry`."""

from __future__ import annotations

import itertools

import numpy as np
import pytest

from pointclouds.geometry import BBox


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

    @pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf")])
    @pytest.mark.parametrize("position", range(4))
    def test_a_non_finite_corner_is_refused(self, bad, position):
        """NaN and infinity are rejected in any position; NaN would otherwise pass an inversion test."""
        corners = [0.0, 0.0, 1.0, 1.0]
        corners[position] = bad

        with pytest.raises(ValueError, match="corners must be finite"):
            BBox(*corners)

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
