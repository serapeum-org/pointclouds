"""Normals, shape features, clusters and trees, each on points whose answer is known."""

from __future__ import annotations

import numpy as np
import pytest

from pointclouds import PointCloud
from pointclouds.classify import features
from pointclouds.classify.clusters import ConnectedComponents, Dbscan
from pointclouds.classify.features import EigenFeatures, Normals
from pointclouds.classify.trees import TreeSegmenter
from pointclouds.errors import UnknownDimensionError
from pointclouds.records import PointRecords


def columns(cloud: PointCloud, *names: str) -> np.ndarray:
    """Return attribute columns side by side."""
    return np.column_stack([cloud.attributes[name] for name in names])


NORMAL = ("normal_x", "normal_y", "normal_z")
SHAPE = ("linearity", "planarity", "sphericity")


@pytest.mark.parametrize("neighbours", [{"k": 12}, {"radius": 3.0}], ids=["nearest", "radius"])
class TestShape:
    """Both ways to choose the neighbours."""

    def test_the_normal_of_a_sampled_plane_is_the_planes_own(self, neighbours):
        """At projected coordinates, where a careless covariance loses its digits; every normal points up."""
        rng = np.random.default_rng(14)
        x, y = rng.uniform(0, 30, (2, 600))
        cloud = PointCloud(155_000 + x, 463_000 + y, 0.5 * x - 0.25 * y)

        out = cloud.apply(Normals(**neighbours)).apply(EigenFeatures(**neighbours))

        expected = np.array([-0.5, 0.25, 1.0]) / np.linalg.norm([-0.5, 0.25, 1.0])
        np.testing.assert_allclose(columns(out, *NORMAL), np.tile(expected, (600, 1)), atol=1e-5)
        assert out.attributes["sphericity"].max() < 1e-5
        assert np.median(out.attributes["planarity"]) > 0.4

    def test_a_wire_a_roof_and_a_crown_are_told_apart(self, neighbours):
        """The highest of the three features names the shape, and the three add up to one.

        A point of the crown with nobody within the radius has no shape, and is left out.
        """
        rng = np.random.default_rng(15)
        noise = rng.normal(0, 0.01, (3, 900))
        t = rng.uniform(0, 12, (3, 300))
        wire = np.array([t[0], np.zeros(300), np.full(300, 40.0)])
        roof = np.array([50 + t[0], t[1], np.full(300, 8.0)])
        crown = np.array([100 + t[0], t[1], 5 + t[2]])
        cloud = PointCloud(*(np.concatenate([wire, roof, crown], axis=1) + noise))

        shape = columns(cloud.apply(EigenFeatures(**neighbours)), *SHAPE)

        assert np.nanmedian(shape[:300, 0]) > 0.95, "wire"
        assert np.nanmedian(shape[300:600, 1]) > 0.5 > np.nanmedian(shape[300:600, 2]), "roof"
        assert np.nanmedian(shape[600:, 2]) > 0.2 > np.nanmedian(shape[:600, 2]), "crown"
        known = ~np.isnan(shape).any(axis=1)
        np.testing.assert_allclose(shape[known].sum(axis=1), 1.0, atol=1e-5)
        assert known.mean() > 0.95

    def test_three_points_are_enough_for_a_plane(self, neighbours):
        """The least that can have a normal."""
        cloud = PointCloud(np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0]), np.zeros(3))

        np.testing.assert_allclose(columns(cloud.apply(Normals(**neighbours)), *NORMAL), [[0, 0, 1]] * 3, atol=1e-6)

    @pytest.mark.parametrize("n", [1, 2, 3, 6])
    def test_points_that_span_no_plane_have_no_shape(self, neighbours, n):
        """Too few, or all on one line: `NaN`, not a made-up direction."""
        cloud = PointCloud(np.arange(float(n)), np.arange(float(n)), np.zeros(n))

        out = cloud.apply(Normals(**neighbours)).apply(EigenFeatures(**neighbours))

        assert np.isnan(columns(out, *NORMAL, *SHAPE)).all()

    def test_the_index_is_asked_for_once(self, neighbours, monkeypatch):
        """Asking checks every point, so asking per batch would cost the square of their number."""
        cloud = PointCloud(*np.random.default_rng(16).uniform(0, 20, (3, 250)))
        monkeypatch.setattr(features, "_BATCH", 10)
        asked, index = [], PointRecords.index
        monkeypatch.setattr(PointRecords, "index", lambda records, dims=2: asked.append(dims) or index(records, dims))

        cloud.apply(Normals(**neighbours))

        assert asked == [3]

    def test_working_in_batches_changes_nothing(self, neighbours, monkeypatch):
        """The size of a batch is about memory only."""
        cloud = PointCloud(*np.random.default_rng(16).uniform(0, 20, (3, 250)))
        whole = columns(cloud.apply(Normals(**neighbours)), *NORMAL)

        monkeypatch.setattr(features, "_BATCH", 60)

        np.testing.assert_array_equal(columns(cloud.apply(Normals(**neighbours)), *NORMAL), whole)


def test_k_counts_the_neighbours_and_not_the_point_itself():
    """With the two nearest, the corner point sees the flat triangle; the third neighbour tilts it."""
    cloud = PointCloud(np.array([0.0, 1.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0, 0.0]), np.array([0.0, 0.0, 0.0, 1.5]))

    two, three = (cloud.apply(Normals(k=k)).attributes["normal_z"][0] for k in (2, 3))

    assert two == pytest.approx(1.0)
    assert three < 0.9


class TestClusters:
    """Points that lie together share a number."""

    @pytest.fixture
    def blobs(self) -> tuple[PointCloud, np.ndarray]:
        """Three round blobs of 100 points, shuffled, with the blob each point is from."""
        rng = np.random.default_rng(18)
        blob = rng.permutation(np.repeat([0, 1, 2], 100))
        centres = np.array([[0.0, 0.0, 0.0], [20.0, 0.0, 0.0], [0.0, 0.0, 20.0]])
        return PointCloud(*(centres[blob] + rng.normal(0, 1, (300, 3))).T), blob

    @pytest.mark.parametrize(
        "method", [ConnectedComponents(4.0), Dbscan(3.0, min_points=4)], ids=["connected", "dbscan"]
    )
    def test_three_blobs_get_three_numbers(self, blobs, method):
        """The third is above the first: height counts. Numbers follow the order of the points."""
        cloud, blob = blobs

        ids = cloud.apply(method).attributes["cluster_id"]

        assert ids.dtype == np.int32
        found = {tuple(np.unique(blob[ids == i])) for i in range(3)}
        assert found == {(0,), (1,), (2,)}
        first_seen = list(dict.fromkeys(ids[ids >= 0].tolist()))
        assert first_seen == [0, 1, 2]
        assert (ids >= 0).mean() > 0.97

    def test_a_thin_bridge_joins_components_but_not_dense_clusters(self):
        """What the density is for."""
        rng = np.random.default_rng(19)
        left, right = rng.uniform(0, 3, (60, 2)), rng.uniform(0, 3, (60, 2)) + [13, 0]
        bridge = np.column_stack([np.arange(3.5, 13, 0.9), np.full(11, 1.5)])
        cloud = PointCloud(*np.concatenate([left, right, bridge]).T, np.zeros(131))

        joined = cloud.apply(ConnectedComponents(1.0)).attributes["cluster_id"]
        apart = cloud.apply(Dbscan(1.0, min_points=6)).attributes["cluster_id"]

        assert len(np.unique(joined[:120])) == 1
        assert len(np.unique(apart[:60])) == len(np.unique(apart[60:120])) == 1
        assert apart[0] != apart[60]
        assert apart[125] == -1
        assert joined[125] == joined[0]

    @pytest.mark.parametrize("nearer", ["left", "right"])
    def test_a_point_beside_two_clusters_joins_the_nearer_whatever_the_order(self, nearer):
        """It is no core point itself, so it does not join them to each other."""
        x = np.array([0.0, 0.1, 0.2, 0.3, 1.1, 1.92, 2.02, 2.12, 2.22])
        if nearer == "right":
            x = 2.22 - x
        between, near, far = x[4], x[3], x[5]
        for order in (np.arange(9), np.arange(9)[::-1], np.random.default_rng(1).permutation(9)):
            cloud = PointCloud(x[order], np.zeros(9), np.zeros(9))

            ids = cloud.apply(Dbscan(0.85, min_points=4)).attributes["cluster_id"]

            by_place = dict(zip(cloud.x.tolist(), ids.tolist(), strict=True))
            assert by_place[between] == by_place[near] != by_place[far]
            assert set(ids.tolist()) == {0, 1}

    def test_a_point_on_its_own_is_a_component_but_noise_by_density(self):
        """Every point has a component, if only its own."""
        cloud = PointCloud(np.array([0.0, 50.0, 0.5]), np.zeros(3), np.zeros(3))

        assert cloud.apply(ConnectedComponents(1.0)).attributes["cluster_id"].tolist() == [0, 1, 0]
        assert cloud.apply(Dbscan(1.0, min_points=2)).attributes["cluster_id"].tolist() == [0, -1, 0]

    def test_a_point_counts_itself_among_the_minimum(self):
        """Three in a row, 1 apart: the middle sees three points and the ends two."""
        row = PointCloud(np.array([0.0, 1.0, 2.0]), np.zeros(3), np.zeros(3))

        assert row.apply(Dbscan(1.0, min_points=3)).attributes["cluster_id"].tolist() == [0, 0, 0]
        assert row.apply(Dbscan(1.0, min_points=4)).attributes["cluster_id"].tolist() == [-1, -1, -1]


class TestTreeSegmenter:
    """A stand of cones."""

    #: The middle of each crown, its radius and the height of its top.
    STAND = np.array([[10, 10, 5, 18], [24, 11, 6, 25], [12, 27, 4, 12], [29, 30, 7, 28], [40, 14, 3, 9]], dtype=float)

    def stand(self, cones: np.ndarray) -> tuple[PointCloud, np.ndarray]:
        """Points on the canopy of the cones and on the ground, with the tree each belongs to (0 for the ground)."""
        rng = np.random.default_rng(20)
        x, y = rng.uniform(0, 45, (2, 12_000))
        away = np.hypot(x[:, None] - cones[:, 0], y[:, None] - cones[:, 1])
        height = np.where(away <= cones[:, 2], cones[:, 3] * (1 - 0.7 * away / cones[:, 2]), 0.0)
        tree = np.where(height.max(axis=1) > 0, height.argmax(axis=1) + 1, 0)
        above = height.max(axis=1)
        return PointCloud(x, y, 0.1 * x + above, height_above_ground=above), tree

    def test_every_point_belongs_to_the_cone_it_was_generated_from(self):
        """Crowns with a gap between them are told apart to the last point; the ground is in no tree."""
        cloud, tree = self.stand(self.STAND)

        ids = cloud.apply(TreeSegmenter(cell_size=0.8, top_spacing=2.5)).attributes["tree_id"]

        assert ids.max() == 5
        assert (ids[tree == 0] == 0).all()
        for number in range(1, 6):
            assert len(np.unique(ids[tree == number])) == 1, "a crown is one tree"
        assert len({ids[tree == number][0] for number in range(1, 6)}) == 5

    def test_touching_crowns_part_where_they_meet(self):
        """The two grow down until they meet in the valley, so only cells across it can be wrong."""
        cloud, tree = self.stand(np.array([[15, 15, 8, 20], [26, 15, 8, 24]], dtype=float))

        ids = cloud.apply(TreeSegmenter(cell_size=0.8, top_spacing=2.5)).attributes["tree_id"]

        first, second = (np.bincount(ids[tree == number]).argmax() for number in (1, 2))
        assert first != second
        crown = tree > 0
        assert (ids[crown] == np.where(tree[crown] == 1, first, second)).mean() > 0.97

    def test_a_crown_ends_at_its_largest_radius(self):
        """Points beyond it are left in no tree."""
        cloud, _ = self.stand(np.array([[20, 20, 15, 30]], dtype=float))

        ids = cloud.apply(TreeSegmenter(cell_size=1.0, max_radius=6.0, top_spacing=5.0)).attributes["tree_id"]

        away = np.hypot(cloud.x - 20, cloud.y - 20)
        assert (ids[away < 4] == 1).all()
        assert (ids[away > 8] == 0).all()

    @pytest.mark.parametrize("toward", [(1, 0), (-1, 0), (0, 1), (0, -1)], ids=["east", "west", "north", "south"])
    def test_a_crown_does_not_reach_across_a_gap(self, toward):
        """One empty cell is enough. What is beyond it is not a top, being near a higher one, so it is in no tree."""
        along = np.array([0.5, 1.5, 2.5, 4.5, 5.5])
        x, y = (along * step for step in toward)
        cloud = PointCloud(x, y, np.zeros(5), height_above_ground=np.array([6.0, 9.0, 6.0, 5.0, 4.0]))

        ids = cloud.apply(TreeSegmenter(cell_size=1.0, top_spacing=4.0)).attributes["tree_id"]

        assert ids.tolist() == [1, 1, 1, 0, 0]

    def test_a_flat_top_is_one_tree(self):
        """Cells of one height beside each other are all the highest; they do not each become a tree."""
        gx, gy = (axis.ravel() for axis in np.meshgrid(np.arange(6.0), np.arange(6.0)))
        cloud = PointCloud(gx, gy, np.full(36, 5.0), height_above_ground=np.full(36, 5.0))

        assert set(cloud.apply(TreeSegmenter(cell_size=1.0)).attributes["tree_id"].tolist()) == {1}

    def test_nothing_tall_enough_and_no_heights_at_all(self):
        """A meadow has no trees; a cloud without heights is asked for them."""
        meadow = PointCloud(np.arange(3.0), np.zeros(3), np.zeros(3), height_above_ground=np.full(3, 0.4))

        assert meadow.apply(TreeSegmenter()).attributes["tree_id"].tolist() == [0, 0, 0]
        bare, segmenter = PointCloud(np.arange(3.0), np.zeros(3), np.zeros(3)), TreeSegmenter()
        with pytest.raises(UnknownDimensionError, match="height_above_ground"):
            bare.apply(segmenter)


@pytest.mark.parametrize(
    ("build", "message"),
    [
        (lambda: Normals(k=1), "k must be at least 2"),
        (lambda: EigenFeatures(radius=0), "radius must be"),
        (lambda: Dbscan(-1.0), "radius must be"),
        (lambda: Dbscan(1.0, min_points=0), "min_points must be at least 1"),
        (lambda: ConnectedComponents(float("inf")), "radius must be"),
        (lambda: TreeSegmenter(cell_size=0), "cell_size must be"),
        (lambda: TreeSegmenter(top_spacing=-1), "top_spacing must be"),
    ],
)
def test_settings_are_checked(build, message):
    """When the object is built."""
    with pytest.raises(ValueError, match=message):
        build()
