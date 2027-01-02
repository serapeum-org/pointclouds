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

        Examples:
            - The codes alone:
                ```python
                >>> import numpy as np
                >>> from pointclouds.classify.noise import NoiseClassifier
                >>> from pointclouds.ops.filter import AttributeRange
                >>> records = PointRecords(np.zeros(2), np.zeros(2), np.array([3.0, -99.0]))
                >>> NoiseClassifier(AttributeRange("z", high=-50)).classify(records).tolist()
                [1, 7]

                ```
        """

    def compute(self, records: PointRecords) -> dict[str, np.ndarray]:
        """Return the codes as the `classification` column.

        Args:
            records: the points to describe.

        Returns:
            The new columns by name, one value per point.

        Examples:
            - The same codes under their column's name:
                ```python
                >>> import numpy as np
                >>> from pointclouds.classify.noise import NoiseClassifier
                >>> from pointclouds.ops.filter import AttributeRange
                >>> records = PointRecords(np.zeros(2), np.zeros(2), np.array([3.0, -99.0]))
                >>> list(NoiseClassifier(AttributeRange("z", high=-50)).compute(records))
                ['classification']

                ```
        """
        return {"classification": self.classify(records)}
