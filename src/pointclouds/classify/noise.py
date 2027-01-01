"""Label noise."""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

import numpy as np

from pointclouds.classify.base import Classifier
from pointclouds.ops.base import Scope, Selector
from pointclouds.records import PointRecords

__all__ = ["NoiseClassifier"]


@dataclass(frozen=True)
class NoiseClassifier(Classifier, kind="classify.noise"):
    """Gives the points a selector picks the ASPRS class for noise, and leaves the others as they are.

    Labelling keeps the evidence: the points can be inspected, and left out later with `~AttributeIn("classification",
    7)`. To remove them at once, use the selector itself.

    Attributes:
        selector: what counts as noise, usually one of :mod:`pointclouds.ops.outliers`.

    Examples:
        - The far point is labelled; the class of the others stays:
            ```python
            >>> import numpy as np
            >>> from pointclouds.ops.outliers import RadiusOutlier
            >>> x = np.array([0.0, 0.1, 0.2, 50.0])
            >>> records = PointRecords(x, np.zeros(4), np.zeros(4), {"classification": [2, 2, 5, 2]})
            >>> NoiseClassifier(RadiusOutlier(radius=1.0)).classify(records).tolist()
            [2, 2, 5, 7]

            ```
    """

    #: The ASPRS codes: low point (noise), and the class of a point nothing was known about.
    NOISE: ClassVar[int] = 7
    UNCLASSIFIED: ClassVar[int] = 1

    selector: Selector

    def __post_init__(self) -> None:
        """Check the selector.

        Raises:
            TypeError: when `selector` is not one.
        """
        if not isinstance(self.selector, Selector):
            raise TypeError(f"NoiseClassifier needs a selector; got {self.selector!r}")

    @property
    def scope(self) -> Scope:
        """What the selector needs."""
        return self.selector.scope

    @property
    def halo(self) -> float:
        """What the selector needs."""
        return self.selector.halo

    def classify(self, records: PointRecords) -> np.ndarray:
        """Return the classes the points have, or "unclassified" if they have none, with the noise marked.

        Args:
            records: the points.

        Returns:
            `(N,)` array of ASPRS class codes, in the type the points have them in, which is uint8 for most.
        """
        if "classification" in records:
            classes = records.column("classification").copy()
        else:
            classes = np.full(len(records), self.UNCLASSIFIED, dtype=np.uint8)
        classes[self.selector.mask(records)] = self.NOISE
        return classes
