"""Машиналық оқыту модельдерін құру."""
from __future__ import annotations

from typing import Any

from sklearn.ensemble import (
    BaggingRegressor,
    GradientBoostingRegressor,
    RandomForestRegressor,
    StackingRegressor,
)
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor

from utils import ALL_MODELS, default_config


def make_bagging(n_estimators: int = 10, max_depth: int = 5, random_state: int = 42) -> BaggingRegressor:
    return BaggingRegressor(
        estimator=DecisionTreeRegressor(max_depth=max_depth, random_state=random_state),
        n_estimators=n_estimators,
        random_state=random_state,
    )


def make_boosting(n_estimators: int = 100, learning_rate: float = 0.1, max_depth: int = 3,
                  random_state: int = 42) -> GradientBoostingRegressor:
    return GradientBoostingRegressor(
        n_estimators=n_estimators,
        learning_rate=learning_rate,
        max_depth=max_depth,
        random_state=random_state,
    )


def make_stacking(dt_max_depth: int = 4, svr_c: float = 1.0, random_state: int = 42) -> StackingRegressor:
    # SVR масштабқа сезімтал, сондықтан StandardScaler-мен Pipeline ішінде.
    # Масштабтау әр fold-та тек оқыту бөлігінде үйретіледі — деректер ағуы жоқ.
    svr = Pipeline([("scaler", StandardScaler()), ("svr", SVR(kernel="rbf", C=svr_c))])
    return StackingRegressor(
        estimators=[
            ("dt", DecisionTreeRegressor(max_depth=dt_max_depth, random_state=random_state)),
            ("svr", svr),
        ],
        final_estimator=RidgeCV(),
    )


def make_tree(max_depth: int = 5, random_state: int = 42) -> DecisionTreeRegressor:
    return DecisionTreeRegressor(max_depth=max_depth, random_state=random_state)


def make_forest(n_estimators: int = 200, max_depth: int = 0, min_samples_leaf: int = 1,
                random_state: int = 42) -> RandomForestRegressor:
    return RandomForestRegressor(
        n_estimators=n_estimators,
        max_depth=None if not max_depth else max_depth,
        min_samples_leaf=min_samples_leaf,
        random_state=random_state,
        n_jobs=-1,
    )


def build_model(name: str, cfg: dict[str, Any] | None = None):
    cfg = cfg or default_config()
    rs = cfg["random_state"]
    if name == "Bagging":
        return make_bagging(**cfg["bagging"], random_state=rs)
    if name == "Gradient Boosting":
        return make_boosting(**cfg["boosting"], random_state=rs)
    if name == "Stacking":
        return make_stacking(**cfg["stacking"], random_state=rs)
    if name == "Decision Tree":
        return make_tree(**cfg["tree"], random_state=rs)
    if name == "Random Forest":
        return make_forest(**cfg["forest"], random_state=rs)
    raise ValueError(f"Белгісіз модель: {name}")


def build_models(cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    cfg = cfg or default_config()
    return {name: build_model(name, cfg) for name in ALL_MODELS if name in cfg["models"]}


def model_params_summary(name: str, cfg: dict[str, Any]) -> str:
    if name == "Bagging":
        b = cfg["bagging"]
        return f"DecisionTree(max_depth={b['max_depth']}) × {b['n_estimators']}"
    if name == "Gradient Boosting":
        g = cfg["boosting"]
        return f"n_estimators={g['n_estimators']}, lr={g['learning_rate']}, max_depth={g['max_depth']}"
    if name == "Stacking":
        s = cfg["stacking"]
        return f"DT(max_depth={s['dt_max_depth']}) + SVR(rbf, C={s['svr_c']}) → RidgeCV"
    if name == "Decision Tree":
        return f"max_depth={cfg['tree']['max_depth']}"
    if name == "Random Forest":
        f = cfg["forest"]
        depth = f["max_depth"] or "None"
        return f"n_estimators={f['n_estimators']}, max_depth={depth}, min_samples_leaf={f['min_samples_leaf']}"
    return ""
