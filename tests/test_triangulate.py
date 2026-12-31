"""The TIN and the outline: `Triangulator`, `ConcaveHull`, and the two `PointCloud` methods over them.

The oracles are areas: a triangulation must cover exactly the convex hull (SciPy computes that independently), and
an outline must enclose the shape the points were scattered in.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy.spatial import ConvexHull

from pointclouds import Mesh, PointCloud
from pointclouds.ops.boundary import ConcaveHull, _loops
from pointclouds.ops.triangulate import Triangulator
from pointclouds.records import PointRecords


def _records(x, y, z=None, **kwargs) -> PointRecords:
    """A table from x and y, flat unless z is given."""
    x = np.asarray(x, dtype=float)
    return PointRecords(x, y, np.zeros(len(x)) if z is None else z, **kwargs)


def _face_areas(mesh: Mesh) -> np.ndarray:
    """The signed x/y area of every face; positive means counter-clockwise."""
    a, b, c = (mesh.vertices[mesh.faces[:, corner], :2] for corner in range(3))
    return 0.5 * ((b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0]))


def _ring_area(ring: np.ndarray) -> float:
    """The signed area a ring encloses."""
    x, y = ring[:, 0] - ring[0, 0], ring[:, 1] - ring[0, 1]
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def _grid(x0, y0, nx, ny, step=1.0) -> tuple[np.ndarray, np.ndarray]:
    """A regular block of points."""
    gx, gy = np.meshgrid(x0 + step * np.arange(nx), y0 + step * np.arange(ny))
    return gx.ravel(), gy.ravel()


@pytest.fixture
def l_shape() -> PointRecords:
    """Points filling an L: a 10 x 10 square with its upper-right 6 x 6 corner missing (area 64)."""
    x, y = _grid(0.0, 0.0, 41, 41, step=0.25)
    keep = ~((x > 4.0) & (y > 4.0))
    return _records(x[keep], y[keep])


class TestTriangulator:
    """Points in, a valid mesh out."""

    @pytest.mark.parametrize("origin", [(0.0, 0.0), (155000.0, 463000.0)], ids=["local", "projected"])
    def test_the_mesh_covers_exactly_the_convex_hull(self, origin):
        """The faces' areas add up to the hull's, near the origin and at projected coordinates alike."""
        rng = np.random.default_rng(0)
        xy = rng.uniform(0, 100, (300, 2)) + origin

        mesh = Triangulator().triangulate(_records(xy[:, 0], xy[:, 1]))

        assert _face_areas(mesh).sum() == pytest.approx(ConvexHull(xy - xy.mean(axis=0)).volume, rel=1e-9)

    def test_vertices_are_the_points_and_faces_index_them(self):
        """Vertex `i` is point `i`, and no face points outside the table."""
        rng = np.random.default_rng(1)
        records = _records(rng.uniform(0, 9, 50), rng.uniform(0, 9, 50), rng.uniform(0, 9, 50), crs=28992)

        mesh = Triangulator().triangulate(records)

        assert np.array_equal(mesh.vertices, records.stack())
        assert mesh.faces.min() >= 0
        assert mesh.faces.max() < 50
        assert mesh.crs == records.crs

    def test_every_face_is_counter_clockwise(self):
        """One orientation throughout, so neighbouring faces agree which way is up."""
        rng = np.random.default_rng(2)

        mesh = Triangulator().triangulate(_records(rng.uniform(0, 9, 200), rng.uniform(0, 9, 200)))

        assert (_face_areas(mesh) > 0).all()

    def test_max_edge_drops_every_longer_triangle(self):
        """No kept triangle has a longer edge, and nothing shorter is lost."""
        rng = np.random.default_rng(3)
        records = _records(rng.uniform(0, 50, 150), rng.uniform(0, 50, 150))
        full, limited = Triangulator().triangulate(records), Triangulator(max_edge=6.0).triangulate(records)

        def longest(mesh):
            corners = mesh.vertices[mesh.faces][:, :, :2]
            return np.linalg.norm(corners - np.roll(corners, -1, axis=1), axis=2).max(axis=1)

        assert longest(limited).max() <= 6.0
        assert len(limited.faces) == int((longest(full) <= 6.0).sum())

    def test_a_point_repeated_in_xy_stays_a_vertex_but_joins_no_face(self):
        """A 2.5-D surface has one height per location; the point count is still the cloud's."""
        records = _records([0, 1, 0, 0], [0, 0, 1, 0], np.array([1.0, 2.0, 3.0, 9.0]))

        mesh = Triangulator().triangulate(records)

        assert mesh.vertices.shape == (4, 3)
        assert len(mesh.faces) == 1

    @pytest.mark.parametrize(
        ("x", "y", "match"),
        [
            ([], [], "0 point"),
            ([0, 1], [0, 1], "2 point"),
            ([0, 1, 2, 3], [0, 1, 2, 3], "all lie on one line"),
            ([5, 5, 5], [5, 5, 5], "all lie on one line"),
            ([0, 1, np.nan], [0, 0, 1], "not finite"),
        ],
        ids=["none", "two", "collinear", "coincident", "nan"],
    )
    def test_points_without_a_triangle_are_refused(self, x, y, match):
        """Each way a triangulation cannot exist says so."""
        with pytest.raises(ValueError, match=match):
            Triangulator().triangulate(_records(x, y))

    @pytest.mark.parametrize("max_edge", [0.0, -1.0, float("nan")])
    def test_an_impossible_edge_limit_is_refused(self, max_edge):
        """An edge has a positive length."""
        with pytest.raises(ValueError, match="max_edge must be positive"):
            Triangulator(max_edge=max_edge)


class TestConcaveHull:
    """The outline of a set of points."""

    def test_an_l_shape_is_traced_within_five_percent(self, l_shape):
        """The outline follows the inner corner; the convex hull cannot."""
        concave, convex = ConcaveHull(max_edge=0.6).ring(l_shape), ConcaveHull().ring(l_shape)

        assert _ring_area(concave) == pytest.approx(64.0, rel=0.05)
        assert _ring_area(convex) > 64.0 * 1.2, "the hull bridges the corner, or the shape proves nothing"

    def test_without_a_limit_it_is_the_convex_hull(self):
        """Every point is inside or on it, and its area is SciPy's hull area."""
        rng = np.random.default_rng(4)
        xy = rng.uniform(0, 30, (80, 2))

        ring = ConcaveHull().ring(_records(xy[:, 0], xy[:, 1]))

        assert _ring_area(ring) == pytest.approx(ConvexHull(xy).volume)

    def test_the_ring_is_open_counter_clockwise_and_made_of_the_points(self, l_shape):
        """No repeated vertex, positive area, no invented coordinate."""
        ring = ConcaveHull(max_edge=0.6).ring(l_shape)
        points = set(zip(l_shape.x.tolist(), l_shape.y.tolist(), strict=True))

        assert len({tuple(vertex) for vertex in ring.tolist()}) == len(ring)
        assert _ring_area(ring) > 0
        assert {tuple(vertex) for vertex in ring.tolist()} <= points

    def test_the_largest_of_several_parts_is_outlined(self):
        """Two blocks too far apart to join: the outline is the bigger one's."""
        small, large = _grid(0, 0, 3, 3), _grid(100, 0, 6, 6)

        ring = ConcaveHull(max_edge=1.5).ring(
            _records(*(np.concatenate(pair) for pair in zip(small, large, strict=True)))
        )

        assert ring[:, 0].min() == 100.0
        assert _ring_area(ring) == pytest.approx(25.0)

    def test_a_hole_is_not_mistaken_for_the_outline(self):
        """A ring of points around a gap: the outer edge comes back, not the inner one."""
        x, y = _grid(0, 0, 11, 11)
        keep = ~((x > 2) & (x < 8) & (y > 2) & (y < 8))

        ring = ConcaveHull(max_edge=1.5).ring(_records(x[keep], y[keep]))

        assert _ring_area(ring) == pytest.approx(100.0)

    def test_parts_touching_at_one_point_come_out_as_separate_loops(self):
        """A figure of eight splits at the shared vertex, so no loop crosses itself."""
        edges = np.array([[0, 1], [1, 2], [2, 0], [2, 3], [3, 4], [4, 2]])

        loops = _loops(edges)

        assert sorted(sorted(loop) for loop in loops) == [[0, 1, 2], [2, 3, 4]]

    def test_a_limit_below_the_point_spacing_is_refused(self):
        """With nothing joined there is nothing to outline."""
        with pytest.raises(ValueError, match="smaller than the spacing"):
            ConcaveHull(max_edge=0.5).ring(_records(*_grid(0, 0, 4, 4)))


class TestPointCloudMethods:
    """`to_mesh` and `boundary` on a cloud."""

    def test_to_mesh_returns_a_mesh_in_the_clouds_crs(self):
        """The facade hands over the triangulator's result."""
        cloud = PointCloud(x=np.array([0.0, 1, 0]), y=np.array([0.0, 0, 1]), z=np.array([5.0, 6, 7]), crs=28992)

        mesh = cloud.to_mesh()

        assert isinstance(mesh, Mesh)
        assert mesh.vertices[:, 2].tolist() == [5.0, 6.0, 7.0]
        assert mesh.crs.to_epsg() == 28992

    def test_the_boundary_of_one_class_clips_that_class_back_out(self, l_shape):
        """Outline the class-9 points, clip with the outline: only class 9 is inside, and nearly all of it."""
        dry_x, dry_y = _grid(5.0, 5.0, 10, 10, step=0.5)
        cloud = PointCloud(
            x=np.concatenate([l_shape.x, dry_x]),
            y=np.concatenate([l_shape.y, dry_y]),
            z=np.zeros(len(l_shape) + len(dry_x)),
            classification=np.repeat([9, 2], [len(l_shape), len(dry_x)]),
        )

        inside = cloud.clip(polygon=cloud.filter(classification=9).boundary(max_edge=0.6))

        assert set(inside.classification.tolist()) == {9}
        assert len(inside) > 0.9 * len(l_shape)

    def test_max_edge_reaches_the_triangulator(self):
        """The limit given to the method is the one applied."""
        cloud = PointCloud(x=np.array([0.0, 1, 0, 9, 10, 9]), y=np.array([0.0, 0, 1, 0, 0, 1]), z=np.zeros(6))

        assert len(cloud.to_mesh(max_edge=2.0).faces) == 2
        assert len(cloud.to_mesh().faces) > 2
