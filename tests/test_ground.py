"""The ground filters on terrain whose true ground is known."""

from __future__ import annotations

import numpy as np
import pytest

from pointclouds import PointCloud
from pointclouds.classify.ground import AxelssonGroundClassifier, PmfGroundClassifier, ZhangGroundClassifier
from pointclouds.records import PointRecords

PMF = PmfGroundClassifier(cell_size=1.0, max_window=33.0)
AXELSSON = AxelssonGroundClassifier(seed_size=30.0)


def terrain(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """A slope of 15 percent with gentle waves on it."""
    return 100 + 0.15 * x + 1.5 * np.sin(x / 12) + np.cos(y / 15)


@pytest.fixture(scope="module")
def town() -> tuple[PointCloud, np.ndarray]:
    """9,000 points over 120 x 120 units: rough ground, a hall of 25 x 25, a small house and some trees.

    Returns:
        The cloud and the mask of its true ground points.
    """
    rng = np.random.default_rng(33)
    x, y = rng.uniform(0, 120, (2, 9_000))
    z = terrain(x, y) + rng.normal(0, 0.03, 9_000)
    ground = np.ones(9_000, dtype=bool)
    for left, bottom, side, height in ((30, 40, 25, 9.0), (80, 20, 8, 5.0)):
        roof = (x > left) & (x < left + side) & (y > bottom) & (y < bottom + side)
        z[roof] = terrain(np.array(left), np.array(bottom)) + height + rng.normal(0, 0.03, roof.sum())
        ground &= ~roof
    crown = (np.hypot(x - 90, y - 90) < 12) & (rng.random(9_000) < 0.6)
    z[crown] += rng.uniform(3, 12, crown.sum())
    return PointCloud(x, y, z, crs="EPSG:28992"), ground & ~crown


@pytest.fixture(scope="module", params=[PMF, AXELSSON], ids=["pmf", "axelsson"])
def classified(request, town):
    """A method and the classes it gives the whole town, worked out once for all the tests below."""
    return request.param, town[0].classify_ground(method=request.param)


class TestOnSlopingGround:
    """Both complete methods, on the same town."""

    def test_buildings_and_trees_are_not_ground_and_the_slope_is(self, town, classified):
        """Every roof and crown point is found, and at most one ground point in a hundred is lost."""
        _, ground = town
        _, codes = classified

        assert set(np.unique(codes)) == {1, 2}
        assert (codes[~ground] == 1).all()
        assert (codes[ground] == 2).mean() > 0.99

    def test_a_tile_agrees_with_the_whole_away_from_its_edge(self, town, classified):
        """The middle of a tile is classified as it is in the whole cloud."""
        cloud, _ = town
        classifier, whole = classified
        in_tile = (np.abs(cloud.x - 60) < 55) & (np.abs(cloud.y - 60) < 55)
        middle = (np.abs(cloud.x - 60) < 15) & (np.abs(cloud.y - 60) < 15)

        of_tile = cloud.select(in_tile).classify_ground(method=classifier)

        np.testing.assert_array_equal(of_tile[middle[in_tile]], whole[middle])

    def test_where_the_cloud_lies_does_not_matter(self, town, classified):
        """Moved by whole cells (of 1 and of 30) to projected coordinates, and up a mountain, it stays the same."""
        cloud, _ = town
        classifier, codes = classified
        moved = PointCloud(cloud.x + 153_000, cloud.y - 463_020, cloud.z + 1000)

        assert (moved.classify_ground(method=classifier) == codes).mean() > 0.999

    def test_the_order_of_the_points_does_not_matter(self, town, classified):
        """The same points shuffled get the same classes."""
        cloud, _ = town
        classifier, codes = classified
        order = np.random.default_rng(2).permutation(len(cloud))

        shuffled = cloud.select(order).classify_ground(method=classifier)

        np.testing.assert_array_equal(shuffled, codes[order])


@pytest.mark.parametrize(
    "classifier", [PMF, AXELSSON, AxelssonGroundClassifier()], ids=["pmf", "axelsson 30", "axelsson"]
)
@pytest.mark.parametrize(("extent", "house"), [(66, 6), (66, 10), (70, 10), (70, 15), (75, 15), (25, 5)])
def test_a_house_in_the_corner_of_the_cloud_is_no_ground(classifier, extent, house):
    """It can be all there is of a cell at the edge, and so hold the lowest point of it."""
    rng = np.random.default_rng(extent + house)
    x, y = rng.uniform(0, extent, (2, 4 * extent**2))
    roof = (x > extent - house) & (y > extent - house)
    cloud = PointCloud(x, y, 0.05 * x + 6.0 * roof + rng.normal(0, 0.03, len(x)))

    codes = cloud.classify_ground(method=classifier)

    assert (codes[roof] == 1).all()
    assert (codes[~roof] == 2).mean() > 0.99


class TestAxelssonWithHousesWhereTheGroundBends:
    """The ground is followed over an edge only where a point is level with the ground it is followed from."""

    @pytest.mark.parametrize("beside", ["top", "foot"])
    @pytest.mark.parametrize("drop", [6.0, 15.0])
    def test_a_house_beside_a_cliff(self, beside, drop):
        """10 by 10 and 5 high, 3 from the edge. The roof is not ground, and both levels of the cliff are."""
        rng = np.random.default_rng(int(drop))
        x, y = rng.uniform(0, 100, (2, 40_000))
        top = x > 47
        left = 50 if beside == "top" else 34
        roof = (x > left) & (x < left + 10) & (y > 40) & (y < 50)
        cloud = PointCloud(x, y, drop * top + 5.0 * roof + rng.normal(0, 0.03, 40_000))

        codes = cloud.classify_ground(method="axelsson")

        assert (codes[roof] == 1).all()
        assert (codes[~roof] == 2).mean() > 0.99

    @pytest.mark.parametrize(
        ("wave", "terrace", "max_angle", "kept"), [(200, 0, 10, 0.94), (100, 0, 20, 0.7), (100, 5, 10, 0.7)]
    )
    def test_houses_on_hills_and_terraces(self, wave, terrace, max_angle, kept):
        """Slopes up to 17 and 32 degrees, and walls of 5. Ground may be lost there, but no house may become ground."""
        rng = np.random.default_rng(wave + terrace)
        x, y = rng.uniform(0, 150, (2, 90_000))

        def terrain(x, y):
            z = 10 * np.sin(2 * np.pi * x / wave) * np.cos(2 * np.pi * y / wave) + 0.05 * x
            return np.round(z / terrace) * terrace if terrace else z

        z, roof = terrain(x, y), np.zeros(90_000, dtype=bool)
        for middle in rng.uniform(15, 135, (8, 2)):
            house = (np.abs(x - middle[0]) < 5) & (np.abs(y - middle[1]) < 5)
            top = terrain(*middle) + 6
            roof |= house & (top > terrain(x, y) + 2)
            z[house & (top > terrain(x, y) + 2)] = top
        cloud = PointCloud(x, y, z + rng.normal(0, 0.03, 90_000))

        codes = cloud.classify_ground(method=AxelssonGroundClassifier(max_angle=max_angle))

        assert (codes[roof] == 2).mean() < 0.01
        assert (codes[~roof] == 2).mean() > kept


def test_a_long_house_along_the_edge_and_a_cliff():
    """Several roofs beside each other hold each other up no more than one does; both levels of a cliff are ground."""
    rng = np.random.default_rng(40)
    x, y = rng.uniform(0, 100, (2, 40_000))
    noise = rng.normal(0, 0.03, 40_000)
    roof = (y > 88) & (x > 20) & (x < 80)

    beside = PointCloud(x, y, 6.0 * roof + noise).classify_ground(method=AxelssonGroundClassifier())
    cliff = PointCloud(x, y, 15.0 * (x > 47) + noise).classify_ground(method=AxelssonGroundClassifier())

    assert (beside[roof] == 1).all()
    assert (beside[~roof] == 2).mean() > 0.99
    assert (cliff == 2).mean() > 0.99


def test_one_window_is_not_enough_for_this_town(town):
    """What the multi-scale filter adds: the single window either misses the hall or eats the slope."""
    cloud, ground = town

    def errors(classifier):
        codes = cloud.classify_ground(method=classifier)
        return (codes[ground] == 1).mean() + (codes[~ground] == 2).mean()

    single = min(errors(ZhangGroundClassifier(window_cells=w, slope_threshold=1.0)) for w in (5, 15, 33))
    assert errors(PMF) < 0.01 < single


def test_the_smallest_settings_are_allowed():
    """A window of one cell and no tolerance: ground is the lowest point of each cell and nothing else.

    The first window of the growing filter is three cells, whatever is asked for: the 9 beside the 5 goes.
    """
    cloud = PointCloud(np.array([0.2, 0.4, 1.5, 3.0]), np.zeros(4), np.array([5.0, 5.1, 9.0, 0.0]))
    strict = ZhangGroundClassifier(cell_size=1.0, window_cells=1, slope_threshold=0.0)

    assert cloud.classify_ground(method=strict).tolist() == [2, 1, 2, 2]
    assert cloud.classify_ground(method=PmfGroundClassifier(max_window=1, slope=0.0)).tolist() == [2, 2, 1, 2]


class TestPmf:
    """What the windows and the empty cells do."""

    def test_what_lies_beyond_a_gap_changes_nothing(self):
        """A point far away makes the grid larger, and used to change the class of points at the edge."""
        x, y = (axis.ravel() for axis in np.meshgrid(np.arange(40.0), np.arange(40.0)))
        slope = PointRecords(x, y, 0.4 * x)
        larger = PointRecords.concatenate([slope, PointRecords([200.0], [200.0], [0.0])])
        classifier = PmfGroundClassifier(max_window=17.0, slope=0.1)

        alone = classifier.classify(slope)

        assert 0 < np.count_nonzero(alone == 1) < 1600, "the uphill edge is lost, which is what could change"
        assert classifier.classify(larger)[:-1].tolist() == alone.tolist()

    @pytest.mark.parametrize("corner", [(0, 0), (39, 39)])
    def test_a_building_on_the_corner_of_the_survey(self, corner):
        """No window that has only the roof in it may count, wherever its middle lies."""
        x, y = (axis.ravel() for axis in np.meshgrid(np.arange(40.0), np.arange(40.0)))
        roof = (abs(x - corner[0]) < 8) & (abs(y - corner[1]) < 8)

        codes = PmfGroundClassifier(max_window=25.0).classify(PointRecords(x, y, 7.0 * roof))

        assert ((codes == 1) == roof).all()

    def test_the_halo_covers_every_window_in_turn(self):
        """Windows 3, 5 and 9 reach 2, 4 and 8 cells, plus the cell the point is in."""
        assert PmfGroundClassifier(cell_size=2.0, max_window=20.0).windows == (3, 5, 9)
        assert PmfGroundClassifier(cell_size=2.0, max_window=20.0).halo == (2 + 4 + 8 + 1) * 2.0

    @pytest.mark.parametrize(
        ("cell_size", "max_window", "windows"),
        [(1.0, 30.0, (3, 5, 9, 17, 29)), (1.0, 33.0, (3, 5, 9, 17, 33)), (0.1, 0.7, (3, 5, 7)), (5.0, 1.0, (3,))],
    )
    def test_the_last_window_is_as_wide_as_was_asked_for(self, cell_size, max_window, windows):
        """Doubling alone would stop at 17 of 30, and a hall 25 wide would stay ground."""
        assert PmfGroundClassifier(cell_size=cell_size, max_window=max_window).windows == windows

    @pytest.mark.parametrize("cell_size", [1.0, 2.0])
    @pytest.mark.parametrize("toward", [0, 45, 90])
    def test_terrain_as_steep_as_the_slope_setting_is_kept(self, cell_size, toward):
        """Even ground of 60 percent. Within one cell it rises as well, and that is no reason to lose its upper half.

        Along the uphill edge, half a window wide, there is no ground beyond to hold the opened grid up.
        """
        x, y = np.random.default_rng(toward).uniform(0, 60, (2, 14_400))
        along = np.cos(np.radians(toward)) * x + np.sin(np.radians(toward)) * y
        classifier = PmfGroundClassifier(cell_size, max_window=9.0, slope=0.6)

        codes = PointCloud(x, y, 0.6 * along).classify_ground(method=classifier)

        inside = (x < 60 - 4.5 - cell_size) & (y < 60 - 4.5 - cell_size)
        assert (codes[inside] == 2).all()

    @pytest.mark.parametrize(("height", "code"), [(0.6, 2), (0.68, 1)])
    def test_the_threshold_grows_by_the_slope_across_the_wider_window(self, height, code):
        """A ledge 4 wide goes at window 5, where the threshold is 0.3 + 0.1 * 1.41 + 0.1 * (5 - 3) = 0.64."""
        gx, gy = (axis.ravel() for axis in np.meshgrid(np.arange(20.0), np.arange(20.0)))
        ledge = (gx >= 8) & (gx < 12)
        filter_ = PmfGroundClassifier(max_window=5, slope=0.1, initial_distance=0.3)

        codes = PointCloud(gx, gy, height * ledge).classify_ground(method=filter_)

        assert set(codes[ledge]) == {code}
        assert set(codes[~ledge]) == {2}

    def test_gaps_between_the_points_are_no_pits(self):
        """Two strips of ground at 0 and at 50 with nothing between: neither pulls the other down or up."""
        x = np.concatenate([np.arange(10.0), np.arange(60.0, 70.0)])
        cloud = PointCloud(np.repeat(x, 10), np.tile(np.arange(10.0), 20), np.repeat(np.where(x < 50, 0.0, 50.0), 10))

        assert (cloud.classify_ground(method="pmf") == 2).all()


class TestAxelsson:
    """The edges of the method."""

    def test_the_ground_reaches_the_edge_of_the_cloud(self):
        """The lowest points do not; the slope beyond them is carried on, not flattened."""
        gx, gy = (axis.ravel() for axis in np.meshgrid(np.arange(60.0), np.arange(60.0)))
        cloud = PointCloud(gx, gy, 0.4 * gx - 0.2 * gy)

        assert (cloud.classify_ground(method="axelsson") == 2).all()

    @pytest.mark.parametrize(("max_angle", "code"), [(10.0, 1), (60.0, 2)])
    def test_a_low_wall_is_told_from_the_ground_by_its_angle(self, max_angle, code):
        """It is 1 high, nearer than `max_distance`, but rises at 45 degrees from the points beside it."""
        gx, gy = (axis.ravel() for axis in np.meshgrid(np.arange(30.0), np.arange(30.0)))
        wall = gx == 14
        classifier = AxelssonGroundClassifier(max_distance=1.5, max_angle=max_angle)

        codes = PointCloud(gx + 500, gy + 500, 1.0 * wall + 40).classify_ground(method=classifier)

        assert set(codes[wall]) == {code}
        assert set(codes[~wall]) == {2}

    def test_the_first_surface_reaches_beyond_the_cloud_on_every_side(self):
        """A point outside it would have no triangle to be compared with."""
        xyz = np.random.default_rng(5).uniform(0, [60, 90, 5], (200, 3))
        classifier = AxelssonGroundClassifier(seed_size=20.0)

        frame = classifier._frame(xyz, classifier._seeds(PointRecords(*xyz.T), xyz))

        width, height = xyz[:, :2].max(axis=0)
        assert frame[:, :2].min(axis=0).tolist() == [-20.0, -20.0]
        np.testing.assert_allclose(frame[:, :2].max(axis=0), [width + 20, height + 20])

    def test_which_cells_the_edge_of_the_cloud_cuts_off(self):
        """Against a loop over the cells, for a cloud that starts within one and is wider than it is high."""
        x, y = np.random.default_rng(6).uniform([[1012], [-37]], [[1100], [20]], (2, 20_000))
        records = PointRecords(x, y, np.zeros(20_000))

        cut_off = AxelssonGroundClassifier(seed_size=20.0)._cut_off(records.stack(), records)

        for left in range(1000, 1100, 20):
            for bottom in range(-40, 20, 20):
                here = (x >= left) & (x < left + 20) & (y >= bottom) & (y < bottom + 20)
                whole = left >= 1012 and bottom >= -37
                assert (cut_off[here] == (not whole)).all(), (left, bottom)

    @pytest.mark.parametrize("extent", [106, 26], ids=["36 cells", "4 cells"])
    @pytest.mark.parametrize("roof", [0.0, 6.0], ids=["no house", "house"])
    def test_only_a_first_point_on_a_roof_is_left_out(self, extent, roof):
        """On a slope of 30 percent, 500 up, where a cell of 6 by 6 in the corner is all house or all ground.

        A first point uphill is above most of the others, and one beside the house is above the plane through its
        neighbours. Neither is a reason to leave it out.
        """
        gx, gy = (axis.ravel() for axis in np.meshgrid(np.arange(0.0, extent), np.arange(0.0, extent)))
        house = (gx >= extent - 6) & (gy >= extent - 6)
        records = PointRecords(gx, gy, 500 + 0.3 * gx + roof * house)
        classifier = AxelssonGroundClassifier(seed_size=20.0)

        left_out = classifier._lowest(records, 20.0) & ~classifier._seeds(records, records.stack())

        assert left_out.sum() == (1 if roof else 0)
        assert house[left_out].all()

    @pytest.mark.parametrize("n", [1, 2, 3])
    def test_a_handful_of_points(self, n):
        """Too few to triangulate among themselves; they are the lowest there are."""
        cloud = PointCloud(np.arange(float(n)), np.zeros(n), np.zeros(n))

        assert cloud.classify_ground(method="axelsson").tolist() == [2] * n

    def test_a_finer_resolution_follows_the_terrain_more_closely(self):
        """On gentle waves 60 long, cells of 10 lose a good part of the ground and cells of 1 next to none."""
        gx, gy = (axis.ravel() for axis in np.meshgrid(np.arange(0, 60, 1.0), np.arange(0, 60, 1.0)))
        cloud = PointCloud(gx, gy, 2 * np.sin(gx / 10))

        coarse, fine = (
            (cloud.classify_ground(method=AxelssonGroundClassifier(resolution=r)) == 2).mean() for r in (10.0, 1.0)
        )

        assert coarse < 0.8
        assert fine > 0.97


@pytest.mark.parametrize(
    ("build", "message"),
    [
        (lambda: PmfGroundClassifier(max_window=0), "max_window must be"),
        (lambda: PmfGroundClassifier(slope=-1), "slope must be"),
        (lambda: PmfGroundClassifier(slope=float("nan")), "slope must be"),
        (lambda: AxelssonGroundClassifier(seed_size=0), "seed_size must be"),
        (lambda: AxelssonGroundClassifier(max_angle=90), "max_angle must be"),
        (lambda: AxelssonGroundClassifier(max_angle=0), "max_angle must be"),
        (lambda: AxelssonGroundClassifier(resolution=-1), "resolution must be"),
    ],
)
def test_settings_are_checked(build, message):
    """When the classifier is built."""
    with pytest.raises(ValueError, match=message):
        build()
