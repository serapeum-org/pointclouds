"""What each point is, and what can be said about it: ground, noise, trees, height, shape, clusters."""

from __future__ import annotations

from pointclouds.classify.base import Classifier
from pointclouds.classify.clusters import ConnectedComponents, Dbscan
from pointclouds.classify.distance import CloudDistance
from pointclouds.classify.features import EigenFeatures, Normals
from pointclouds.classify.ground import (
    AxelssonGroundClassifier,
    GroundClassifier,
    PmfGroundClassifier,
    ZhangGroundClassifier,
    classify_ground,
)
from pointclouds.classify.height import HeightAboveGround, HeightAboveTerrain
from pointclouds.classify.noise import NoiseClassifier
from pointclouds.classify.trees import TreeDetector, TreeSegmenter, TreeTops, detect_trees

__all__ = [
    "AxelssonGroundClassifier",
    "Classifier",
    "CloudDistance",
    "ConnectedComponents",
    "Dbscan",
    "EigenFeatures",
    "GroundClassifier",
    "HeightAboveGround",
    "HeightAboveTerrain",
    "NoiseClassifier",
    "Normals",
    "PmfGroundClassifier",
    "TreeDetector",
    "TreeSegmenter",
    "TreeTops",
    "ZhangGroundClassifier",
    "classify_ground",
    "detect_trees",
]
