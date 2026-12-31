"""What every classifier has in common."""

from __future__ import annotations

from abc import abstractmethod

import numpy as np

from pointclouds.ops.base import Annotator
from pointclouds.records import PointRecords

__all__ = ["Classifier"]


class Classifier(Annotator):
    """An annotator whose column is `classification`: it gives every point an ASPRS class code.

    A subclass answers :meth:`classify`. Used as an operation it returns the points with their new classes; asked
    directly it returns the codes alone.

    Examples:
        - The codes, and the points carrying them:
            ```python
            >>> import numpy as np
            >>> from pointclouds.classify.ground import ZhangGroundClassifier
            >>> gx, gy = (axis.ravel() for axis in np.meshgrid(np.arange(4.0), np.arange(4.0)))
            >>> records = PointRecords(gx, gy, np.where((gx == 1) & (gy == 1), 9.0, 0.0))
            >>> classifier = ZhangGroundClassifier(window_cells=3)
            >>> int((classifier.classify(records) == 1).sum())
            1
            >>> "classification" in classifier.apply(records)
            True

            ```
    """

    @abstractmethod
    def classify(self, records: PointRecords) -> np.ndarray:
        """Decide the class of every point.

        Args:
            records: the points.

        Returns:
            `(N,)` uint8 array of ASPRS class codes.
        """

    def compute(self, records: PointRecords) -> dict[str, np.ndarray]:
        """Return the codes as the `classification` column."""
        return {"classification": self.classify(records)}
