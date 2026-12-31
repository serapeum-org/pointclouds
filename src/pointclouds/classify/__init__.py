"""What each point is, and what can be said about it: ground, noise, trees, height, distance."""

from __future__ import annotations

from pointclouds.classify.base import Classifier
from pointclouds.classify.distance import CloudDistance
from pointclouds.classify.ground import (
    AxelssonGroundClassifier,
    GroundClassifier,
    PmfGroundClassifier,
    ZhangGroundClassifier,
    classify_ground,
)
from pointclouds.classify.height import HeightAboveGround, HeightAboveTerrain
from pointclouds.classify.noise import NoiseClassifier
from pointclouds.classify.trees import TreeDetector, TreeTops, detect_trees

__all__ = [
    "AxelssonGroundClassifier",
    "Classifier",
    "CloudDistance",
    "GroundClassifier",
    "HeightAboveGround",
    "HeightAboveTerrain",
    "NoiseClassifier",
    "PmfGroundClassifier",
    "TreeDetector",
    "TreeTops",
    "ZhangGroundClassifier",
    "classify_ground",
    "detect_trees",
]
