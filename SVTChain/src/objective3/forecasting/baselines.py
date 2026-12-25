from __future__ import annotations

import numpy as np
import pandas as pd


class PersistenceModel:
    name = "persistence"

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> "PersistenceModel":
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return np.clip(X["lag_0"].to_numpy(dtype=float), 0.0, None)


class SeasonalPersistenceModel:
    name = "seasonal_persistence"

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> "SeasonalPersistenceModel":
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        fallback = X["rolling_mean_96"].to_numpy(dtype=float)
        seasonal = X.get("lag_96", pd.Series(fallback, index=X.index)).to_numpy(dtype=float)
        return np.clip(np.where(np.isfinite(seasonal), seasonal, fallback), 0.0, None)

