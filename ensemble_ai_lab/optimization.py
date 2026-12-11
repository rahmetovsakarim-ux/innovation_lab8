"""Гиперпараметрлерді оңтайландыру (GridSearchCV / RandomizedSearchCV).

Іздеу тек оқыту жиынында кросс-валидациямен жүреді. Тест жиыны іздеу аяқталған
соң бір рет — соңғы бағалау үшін ғана қолданылады.
"""
from __future__ import annotations

import time
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import GridSearchCV, KFold, RandomizedSearchCV, cross_val_score

from data_loader import split_data
from evaluation import compute_metrics
from models import build_model

SEARCH_SPACES: dict[str, dict[str, list]] = {
    "Gradient Boosting": {
        "n_estimators": [50, 100, 200],
        "learning_rate": [0.03, 0.05, 0.1],
        "max_depth": [2, 3, 4],
        "subsample": [0.8, 1.0],
    },
    "Bagging": {
        "n_estimators": [10, 30, 60],
        "estimator__max_depth": [3, 5, 7, None],
        "max_samples": [0.7, 1.0],
    },
    "Random Forest": {
        "n_estimators": [100, 200],
        "max_depth": [3, 5, 8, None],
        "min_samples_leaf": [1, 3, 5],
        "max_features": [1.0, "sqrt", 0.5],
    },
    "Stacking": {
        "dt__max_depth": [3, 4, 5],
        "svr__svr__C": [1.0, 10.0, 100.0],
    },
}


def n_combinations(model_name: str) -> int:
    return int(np.prod([len(v) for v in SEARCH_SPACES[model_name].values()]))


def run_search(cfg: dict[str, Any], model_name: str, method: str = "grid",
               n_iter: int = 20, cv: int = 5) -> dict[str, Any]:
    if model_name not in SEARCH_SPACES:
        raise ValueError(f"{model_name} үшін іздеу кеңістігі анықталмаған.")
    if cv < 2:
        raise ValueError("Fold саны кемінде 2 болуы керек.")
    split = split_data(cfg["test_size"], cfg["random_state"])
    rs = cfg["random_state"]
    kf = KFold(n_splits=cv, shuffle=True, random_state=rs)
    base = build_model(model_name, cfg)
    space = SEARCH_SPACES[model_name]

    # Оңтайландыруға дейін: ағымдағы параметрлер
    t0 = time.perf_counter()
    before_cv = -cross_val_score(clone(base), split.X_train, split.y_train, cv=kf,
                                 scoring="neg_root_mean_squared_error")
    before_model = clone(base).fit(split.X_train, split.y_train)
    before_test = compute_metrics(split.y_test, before_model.predict(split.X_test))

    if method == "grid":
        search = GridSearchCV(clone(base), space, cv=kf, scoring="neg_root_mean_squared_error",
                              n_jobs=-1, refit=True)
    else:
        n_iter = max(1, min(n_iter, n_combinations(model_name)))
        search = RandomizedSearchCV(clone(base), space, n_iter=n_iter, cv=kf,
                                    scoring="neg_root_mean_squared_error", n_jobs=-1,
                                    refit=True, random_state=rs)
    ts = time.perf_counter()
    search.fit(split.X_train, split.y_train)
    search_time = time.perf_counter() - ts

    # Соңғы бағалау: тест жиыны тек осында
    after_test = compute_metrics(split.y_test, search.best_estimator_.predict(split.X_test))

    cvr = pd.DataFrame(search.cv_results_)
    table = (cvr[["rank_test_score", "params", "mean_test_score", "std_test_score", "mean_fit_time"]]
             .assign(mean_test_score=lambda d: -d["mean_test_score"])
             .rename(columns={"rank_test_score": "Орын", "params": "Параметрлер",
                              "mean_test_score": "CV RMSE (орт.)", "std_test_score": "CV RMSE (std)",
                              "mean_fit_time": "Оқыту уақыты, с"})
             .sort_values("Орын").reset_index(drop=True))
    table["Параметрлер"] = table["Параметрлер"].apply(lambda p: ", ".join(f"{k}={v}" for k, v in p.items()))

    return {
        "model": model_name,
        "method": "GridSearchCV" if method == "grid" else "RandomizedSearchCV",
        "cv": cv,
        "n_candidates": int(len(cvr)),
        "best_params": {k: (v if not isinstance(v, np.generic) else v.item())
                        for k, v in search.best_params_.items()},
        "before": {"cv_rmse_mean": float(before_cv.mean()), "cv_rmse_std": float(before_cv.std(ddof=1)),
                   "test": before_test},
        "after": {"cv_rmse_mean": float(-search.best_score_),
                  "cv_rmse_std": float(cvr.loc[search.best_index_, "std_test_score"]),
                  "test": after_test},
        "search_time": search_time,
        "total_time": time.perf_counter() - t0,
        "table": table,
    }
