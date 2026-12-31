"""`SpatialIndex`: neighbour queries over a set of points.

The oracle throughout is a brute-force distance matrix, which is slow but cannot be wrong in the way a tree can.
"""

from __future__ import annotations

import numpy as np
import pytest

from pointclouds.index import SpatialIndex


def _distances(points: np.ndarray, targets: np.ndarray) -> np.ndarray:
    """The full `(M, N)` matrix of distances from each target to each point."""
    return np.linalg.norm(targets[:, None, :] - points[None, :, :], axis=2)


@pytest.fixture(params=[2, 3], ids=["2-D", "3-D"])
def scattered(request) -> tuple[np.ndarray, np.ndarray]:
    """Sixty random points and twenty random targets, in two or three dimensions."""
    rng = np.random.default_rng(request.param)
    return rng.uniform(0, 100, (60, request.param)), rng.uniform(0, 100, (20, request.param))


class TestConstruction:
    """Building an index."""

    def test_length_and_dimensions(self):
        """The index reports how many points it holds and over how many axes."""
        index = SpatialIndex(np.zeros((7, 3)))

        assert len(index) == 7
        assert index.dims == 3

    def test_an_empty_index_is_allowed(self):
        """No points is a valid, if uninteresting, index."""
        index = SpatialIndex(np.empty((0, 2)))

        assert len(index) == 0
        assert index.within(np.array([[0.0, 0.0]]), radius=5.0).tolist() == [[]]

    @pytest.mark.parametrize("shape", [(5,), (2, 2, 2)])
    def test_coordinates_must_be_two_dimensional(self, shape):
        """One row per point, one column per axis."""
        with pytest.raises(ValueError, match=r"must be an \(N, d\) array"):
            SpatialIndex(np.zeros(shape))


class TestNearest:
    """The closest indexed points to a target."""

    def test_it_matches_a_brute_force_search(self, scattered):
        """The nearest point and its distance agree with the full distance matrix."""
        points, targets = scattered
        expected = _distances(points, targets)

        distance, index = SpatialIndex(points).nearest(targets)

        assert index.tolist() == expected.argmin(axis=1).tolist()
        np.testing.assert_allclose(distance, expected.min(axis=1))

    def test_k_neighbours_are_returned_nearest_first(self, scattered):
        """With `k > 1` the result has a column per neighbour, in order of distance."""
        points, targets = scattered
        expected = np.sort(_distances(points, targets), axis=1)[:, :4]

        distance, index = SpatialIndex(points).nearest(targets, k=4)

        assert index.shape == distance.shape == (len(targets), 4)
        np.testing.assert_allclose(distance, expected)

    def test_a_target_on_a_point_finds_it_at_distance_zero(self):
        """A coincident target is its own nearest point."""
        points = np.array([[0.0, 0.0], [5.0, 5.0]])

        distance, index = SpatialIndex(points).nearest(points)

        assert index.tolist() == [0, 1]
        assert distance.tolist() == [0.0, 0.0]


class TestWithin:
    """Every indexed point inside a radius."""

    def test_it_matches_a_brute_force_search(self, scattered):
        """The set of points in range of each target agrees with the full distance matrix."""
        points, targets = scattered
        expected = _distances(points, targets) <= 25.0

        found = SpatialIndex(points).within(targets, radius=25.0)

        assert [sorted(hits) for hits in found] == [np.flatnonzero(row).tolist() for row in expected]

    def test_a_point_exactly_at_the_radius_is_included(self):
        """The radius is inclusive."""
        index = SpatialIndex(np.array([[3.0, 4.0]]))

        assert index.within(np.array([[0.0, 0.0]]), radius=5.0).tolist() == [[0]]

    def test_a_target_with_nothing_in_range_gets_an_empty_list(self):
        """No hit is an empty list, not an error or a missing entry."""
        found = SpatialIndex(np.array([[0.0, 0.0]])).within(np.array([[0.0, 0.0], [50.0, 50.0]]), radius=1.0)

        assert found.tolist() == [[0], []]


class TestNeighbours:
    """Each indexed point's own neighbours."""

    def test_a_point_is_not_its_own_neighbour(self, scattered):
        """The zero-distance match with itself is dropped."""
        points, _ = scattered

        distance, index = SpatialIndex(points).neighbours(3)

        assert index.shape == distance.shape == (len(points), 3)
        assert not (index == np.arange(len(points))[:, None]).any()
        assert (distance > 0).all()

    def test_it_matches_a_brute_force_search(self, scattered):
        """The k smallest non-self distances agree with the full distance matrix."""
        points, _ = scattered
        full = _distances(points, points)
        np.fill_diagonal(full, np.inf)

        distance, _ = SpatialIndex(points).neighbours(5)

        np.testing.assert_allclose(distance, np.sort(full, axis=1)[:, :5])

    @pytest.mark.parametrize("k", [1, 2, 4])
    def test_coincident_points_are_neighbours_of_each_other_not_of_themselves(self, k):
        """With several points at one place, the tree may list any of them first; none may get itself."""
        points = np.repeat([[0.0, 0.0], [5.0, 0.0], [9.0, 9.0]], [6, 2, 1], axis=0)
        full = _distances(points, points)
        np.fill_diagonal(full, np.inf)

        distance, index = SpatialIndex(points).neighbours(k)

        own = np.arange(len(points))[:, None]
        assert not (index == own).any(), "no point is its own neighbour"
        assert all(len(set(row)) == k for row in index.tolist()), "and none is listed twice"
        np.testing.assert_allclose(distance, np.sort(full, axis=1)[:, :k])
        np.testing.assert_allclose(distance, full[own, index])

    def test_too_few_points_pads_with_infinity(self):
        """Asking for more neighbours than exist marks the missing ones, as the underlying tree does."""
        distance, index = SpatialIndex(np.array([[0.0, 0.0], [1.0, 0.0]])).neighbours(3)

        assert distance[0].tolist() == [1.0, np.inf, np.inf]
        assert index[0].tolist() == [1, 2, 2]
