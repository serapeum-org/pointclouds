"""How points are spread over the nodes of an octree."""

from __future__ import annotations

import numpy as np
import pytest

from pointclouds.io.octree import Octree

STEP = 0.01


def places(shape: str, count: int = 20_000) -> np.ndarray:
    """Return points of some shape on a grid of `STEP`, far from the origin."""
    xyz = np.random.default_rng(3).uniform(0, 50, (count, 3))
    if shape == "plane":
        xyz[:, 2] = 0
    if shape == "clump":
        xyz[: count // 2] *= 1e-2
    if shape == "one place":
        xyz[:] = 0
    return np.round((xyz + (155_000, 463_000, -5)) / STEP) * STEP


@pytest.mark.parametrize("shape", ["box", "plane", "clump", "one place"])
class TestEveryShape:
    """What holds for any points."""

    def test_every_point_is_in_one_node(self, shape):
        """None is lost, none is given twice, and a node lists its points in the order they had."""
        xyz = places(shape)

        nodes = list(Octree.around(xyz, STEP).nodes(xyz))

        assert np.array_equal(np.sort(np.concatenate([node.points for node in nodes])), np.arange(len(xyz)))
        assert all(np.all(np.diff(node.points) > 0) for node in nodes)
        assert len({node.key for node in nodes}) == len(nodes)

    def test_a_node_lies_inside_its_parent(self, shape):
        """Which is there, and comes first: a reader walks down from the root and stops where a node is missing."""
        xyz = places(shape)
        seen = {(-1, 0, 0, 0)}

        for node in Octree.around(xyz, STEP).nodes(xyz):
            level, x, y, z = node.key
            assert (level - 1, x // 2, y // 2, z // 2) in seen
            seen.add(node.key)

    def test_no_point_is_near_a_plane(self, shape):
        """It is half a step inside its node, so rounding in a reader cannot put it on the other side."""
        xyz = places(shape)
        octree = Octree.around(xyz, STEP)

        for node in octree.nodes(xyz):
            level, *cube = node.key
            side = octree.side / 2**level
            inside = xyz[node.points] - octree.low - np.array(cube) * side
            assert inside[:, :2].min() > 0.4 * STEP
            assert inside[:, :2].max() < side - 0.4 * STEP

    def test_no_child_is_made_for_a_few_points(self, shape):
        """They stay with the parent. What a child does get it may hand on, but only to children worth making."""
        xyz = places(shape)
        nodes = {node.key: len(node.points) for node in Octree.around(xyz, STEP).nodes(xyz)}

        def below(key):
            level, x, y, z = key
            children = [(level + 1, 2 * x + i, 2 * y + j, 2 * z + k) for i in (0, 1) for j in (0, 1) for k in (0, 1)]
            return nodes[key] + sum(below(child) for child in children if child in nodes)

        assert all(below(key) > Octree.FEW for key in nodes if key != (0, 0, 0, 0))


class TestLevels:
    """What reading the first levels gives."""

    def test_the_spacing_halves(self):
        """The first level is an even view of the whole, and every further one is about four times as dense."""
        xyz = places("plane", 200_000)
        octree = Octree.around(xyz, STEP)
        counts = np.zeros(octree.depth + 1, dtype=int)
        for node in octree.nodes(xyz):
            counts[node.key[0]] += len(node.points)
            if node.key == (0, 0, 0, 0):
                cells = np.floor((xyz[node.points] - octree.low) / octree.spacing)
                assert len(np.unique(cells, axis=0)) == len(cells), "the root has one point for a cell"

        covered = (50 / octree.spacing) ** 2
        assert counts[0] == pytest.approx(covered, rel=0.05)
        assert counts[1] == pytest.approx(4 * covered, rel=0.05)

    def test_few_points_are_one_node(self):
        """So a small file has a single chunk."""
        xyz = places("box", 100)

        assert [node.key for node in Octree.around(xyz, STEP).nodes(xyz)] == [(0, 0, 0, 0)]

    @pytest.mark.parametrize(("left", "levels"), [(100, [0]), (101, [0, 1])])
    def test_a_child_is_made_for_more_than_a_hundred(self, left, levels):
        """That many of one place, beside the one the root keeps for its cell. No node is empty."""
        xyz = np.zeros((left + 1, 3))

        nodes = list(Octree((-0.005, -0.005, -0.005), 1.28, 3).nodes(xyz))

        assert [node.key[0] for node in nodes][:2] == levels
        assert all(len(node.points) for node in nodes)
        assert sum(len(node.points) for node in nodes) == left + 1

    def test_a_child_that_is_not_made_leaves_no_empty_node(self):
        """Exactly a hundred points in one child, which stay with the root, beside one with more, which is made."""
        few, many = np.zeros((101, 3)), np.full((102, 3), 0.7)
        xyz = np.concatenate([few, many])

        nodes = list(Octree((-0.005, -0.005, -0.005), 1.28, 3).nodes(xyz))

        assert [(node.key, len(node.points) > 0) for node in nodes][:2] == [((0, 0, 0, 0), True), ((1, 1, 1, 1), True)]
        assert (len(nodes[0].points), all(len(node.points) for node in nodes)) == (102, True)

    def test_no_point_makes_no_node(self):
        """And the octree still has a size, which the header of a file needs."""
        octree = Octree.around(np.empty((0, 3)), STEP)

        assert list(octree.nodes(np.empty((0, 3)))) == []
        assert octree.side == 128 * STEP
        assert octree.middle == pytest.approx((octree.halfsize - STEP / 2,) * 3)

    def test_an_extent_beyond_the_deepest_level(self):
        """What is left at the last level stays there, more than one point to a cell."""
        xyz = np.concatenate([np.zeros((200, 3)), np.full((200, 3), 2.0**40)])
        xyz[:200, 0] = np.arange(200)

        nodes = list(Octree.around(xyz, 1.0).nodes(xyz))

        assert max(node.key[0] for node in nodes) == Octree._DEEPEST
        assert sum(len(node.points) for node in nodes) == 400
