from __future__ import annotations

from sklearn.ensemble import (
    GradientBoostingRegressor,
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .baselines import PersistenceModel, SeasonalPersistenceModel


def create_model(name: str, seed: int):
    registry = {
        "persistence": lambda: PersistenceModel(),
        "seasonal_persistence": lambda: SeasonalPersistenceModel(),
        "ridge": lambda: make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
        "gradient_boosting": lambda: GradientBoostingRegressor(
            random_state=seed,
            n_estimators=16,
            max_depth=2,
            min_samples_leaf=12,
            learning_rate=0.05,
            loss="squared_error",
        ),
        "random_forest": lambda: RandomForestRegressor(
            random_state=seed,
            n_estimators=5,
            max_depth=6,
            min_samples_leaf=12,
            max_samples=0.20,
            n_jobs=1,
        ),
    }
    if name not in registry:
        raise KeyError(f"Unknown forecasting model: {name}")
    return registry[name]()


def create_quantile_model(name: str, quantile: float, seed: int):
    """Create a deterministic direct-quantile regressor.

    The novelty profile intentionally uses standard, auditable estimators.  Its
    contribution is the calibrated forecast-to-decision coupling rather than a
    proprietary deep architecture.
    """

    q = float(quantile)
    if not 0.0 < q < 1.0:
        raise ValueError("quantile must lie strictly between zero and one")
    registry = {
        "gradient_boosting_quantile": lambda: GradientBoostingRegressor(
            loss="quantile",
            alpha=q,
            random_state=int(seed),
            n_estimators=40,
            max_depth=2,
            min_samples_leaf=12,
            learning_rate=0.05,
        ),
        "hist_gradient_boosting_quantile": lambda: HistGradientBoostingRegressor(
            loss="quantile",
            quantile=q,
            random_state=int(seed),
            max_iter=50,
            max_leaf_nodes=15,
            min_samples_leaf=12,
            learning_rate=0.05,
            l2_regularization=0.1,
        ),
    }
    if name not in registry:
        raise KeyError(f"Unknown quantile forecasting model: {name}")
    return registry[name]()


def create_event_classifier(name: str, seed: int):
    """Create a probabilistic EV-arrival classifier with ``predict_proba``."""

    registry = {
        "hist_gradient_boosting_classifier": lambda: HistGradientBoostingClassifier(
            random_state=int(seed),
            max_iter=60,
            max_leaf_nodes=15,
            min_samples_leaf=12,
            learning_rate=0.05,
            l2_regularization=0.1,
        ),
        "logistic_regression": lambda: make_pipeline(
            StandardScaler(),
            LogisticRegression(
                random_state=int(seed),
                max_iter=1000,
                class_weight="balanced",
            ),
        ),
        "random_forest_classifier": lambda: RandomForestClassifier(
            random_state=int(seed),
            n_estimators=40,
            max_depth=8,
            min_samples_leaf=8,
            class_weight="balanced_subsample",
            n_jobs=1,
        ),
    }
    if name not in registry:
        raise KeyError(f"Unknown EV-event classifier: {name}")
    return registry[name]()
