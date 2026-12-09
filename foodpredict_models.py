from __future__ import annotations

import numpy as np


class AverageRegressor:
    """Equal-weight average over already-fitted regression pipelines."""

    def __init__(self, estimators):
        self.estimators = list(estimators)

    def predict(self, x):
        predictions = [np.asarray(estimator.predict(x), dtype=float) for estimator in self.estimators]
        return np.mean(np.vstack(predictions), axis=0)
