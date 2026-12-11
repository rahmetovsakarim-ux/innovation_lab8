"""Эксперименттерді жүргізу және кросс-валидация."""
from __future__ import annotations

import time
import uuid
from typing import Any, Callable

import numpy as np
from sklearn.base import clone
from sklearn.model_selection import KFold, cross_val_score

from data_loader import DATASET_NAME, split_data
from evaluation import compute_metrics, ranking_table
from models import build_model, model_params_summary
from utils import ALL_MODELS, now_str, validate_config

ProgressFn = Callable[[int, int, str], None]


def run_experiment(cfg: dict[str, Any], progress: ProgressFn | None = None,
                   label: str = "") -> dict[str, Any]:
    """Таңдалған модельдерді бір train/test бөлінісінде оқытып, тест жиынында бағалайды."""
    errors = validate_config(cfg)
    if errors:
        raise ValueError("\n".join(errors))

    t0 = time.perf_counter()
    split = split_data(cfg["test_size"], cfg["random_state"])
    names = [m for m in ALL_MODELS if m in cfg["models"]]
    results: dict[str, dict] = {}
    fitted: dict[str, Any] = {}

    for i, name in enumerate(names):
        if progress:
            progress(i, len(names), name)
        try:
            model = build_model(name, cfg)
            ts = time.perf_counter()
            model.fit(split.X_train, split.y_train)
            fit_time = time.perf_counter() - ts
            preds = model.predict(split.X_test)
            m = compute_metrics(split.y_test, preds)
            results[name] = {**m, "fit_time": fit_time, "predictions": preds.tolist(),
                             "params": model_params_summary(name, cfg), "status": "ok"}
            fitted[name] = model
        except Exception as exc:  # бір модельдің қатесі бүкіл экспериментті тоқтатпайды
            results[name] = {"status": "error", "error": str(exc),
                             "params": model_params_summary(name, cfg)}
    if progress:
        progress(len(names), len(names), "")

    ranking = ranking_table(results)
    ok = ranking[ranking["status"] == "ok"]
    best = ok.iloc[0]["Модель"] if not ok.empty else None
    return {
        "id": uuid.uuid4().hex[:8],
        "label": label,
        "timestamp": now_str(),
        "dataset": DATASET_NAME,
        "config": cfg,
        "n_train": int(len(split.y_train)),
        "n_test": int(len(split.y_test)),
        "y_test": split.y_test.tolist(),
        "test_index": split.test_index.tolist(),
        "results": results,
        "best_model": best,
        "runtime": time.perf_counter() - t0,
        "cv": None,
        "importance": {},
        "_models": fitted,  # тек сессия ішінде, тарихқа сақталмайды
    }


def run_cross_validation(cfg: dict[str, Any], models: list[str], n_splits: int = 5,
                         progress: ProgressFn | None = None) -> dict[str, Any]:
    """K-fold CV тек оқыту жиынында — тест жиыны қатыспайды."""
    split = split_data(cfg["test_size"], cfg["random_state"])
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=cfg["random_state"])
    out: dict[str, Any] = {"n_splits": n_splits, "scores": {}, "time": 0.0}
    t0 = time.perf_counter()
    for i, name in enumerate(models):
        if progress:
            progress(i, len(models), name)
        est = clone(build_model(name, cfg))
        scores = -cross_val_score(est, split.X_train, split.y_train, cv=kf,
                                  scoring="neg_root_mean_squared_error", n_jobs=1)
        out["scores"][name] = {"folds": scores.tolist(), "mean": float(np.mean(scores)),
                               "std": float(np.std(scores, ddof=1))}
    if progress:
        progress(len(models), len(models), "")
    out["time"] = time.perf_counter() - t0
    return out


def experiment_summary(exp: dict[str, Any]) -> dict[str, Any]:
    """Тарихқа сақталатын жинақы нұсқа (болжамдар мен модель объектілерінсіз)."""
    return {
        "id": exp["id"],
        "label": exp.get("label", ""),
        "timestamp": exp["timestamp"],
        "dataset": exp["dataset"],
        "config": exp["config"],
        "n_train": exp["n_train"],
        "n_test": exp["n_test"],
        "best_model": exp["best_model"],
        "runtime": exp["runtime"],
        "metrics": {
            n: {k: r.get(k) for k in ("RMSE", "MAE", "R2", "fit_time", "status", "params")}
            for n, r in exp["results"].items()
        },
        "cv": {n: {"mean": s["mean"], "std": s["std"]} for n, s in exp["cv"]["scores"].items()}
        if exp.get("cv") else None,
    }
