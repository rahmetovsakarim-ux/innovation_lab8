"""Метрикалар, қалдықтар және белгілердің маңыздылығы."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def compute_metrics(y_true, y_pred) -> dict[str, float]:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    if y_true.shape != y_pred.shape or y_true.size == 0:
        raise ValueError("Нақты және болжанған мәндердің өлшемі сәйкес емес немесе бос.")
    return {
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "R2": float(r2_score(y_true, y_pred)),  # теріс болуы мүмкін — өзгертпейміз
    }


def residuals(y_true, y_pred) -> np.ndarray:
    """residual = y_true - y_pred"""
    return np.asarray(y_true, dtype=float) - np.asarray(y_pred, dtype=float)


def residual_stats(y_true, y_pred) -> dict[str, float]:
    r = residuals(y_true, y_pred)
    sd = float(r.std(ddof=1)) if r.size > 1 else 0.0
    rmse = float(np.sqrt(np.mean(r ** 2)))
    return {
        "mean": float(r.mean()),
        "median": float(np.median(r)),
        "std": sd,
        "skew": float(stats.skew(r)) if r.size > 2 else 0.0,
        "min": float(r.min()),
        "max": float(r.max()),
        "share_within_1rmse": float(np.mean(np.abs(r) <= rmse)),
        "share_large": float(np.mean(np.abs(r) > 2 * sd)) if sd > 0 else 0.0,
        "n_large": int(np.sum(np.abs(r) > 2 * sd)) if sd > 0 else 0,
        # Қалдық пен болжам арасындағы Spearman корреляциясы — заңдылықтың өрескел индикаторы
        "corr_pred_resid": float(stats.spearmanr(y_pred, r).statistic) if r.size > 2 else 0.0,
    }


def ranking_table(results: dict[str, dict]) -> pd.DataFrame:
    """Сәтті оқытылған модельдерді RMSE бойынша өсу ретімен сұрыптайды."""
    rows = []
    for name, res in results.items():
        rows.append({
            "Модель": name,
            "RMSE": res.get("RMSE"),
            "MAE": res.get("MAE"),
            "R²": res.get("R2"),
            "Оқыту уақыты, с": res.get("fit_time"),
            "status": res.get("status", "ok"),
            "error": res.get("error", ""),
        })
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    ok = df[df["status"] == "ok"].sort_values("RMSE", kind="mergesort")
    bad = df[df["status"] != "ok"]
    df = pd.concat([ok, bad], ignore_index=True)
    df.insert(0, "Орын", [i + 1 if s == "ok" else None for i, s in enumerate(df["status"])])
    df["Статус"] = [
        "Қате" if s != "ok" else ("Ең жақсы" if i == 0 else "Сәтті")
        for i, s in enumerate(df["status"])
    ]
    return df


def has_native_importance(model) -> bool:
    return hasattr(model, "feature_importances_")


def native_importance(model, feature_names: list[str]) -> pd.DataFrame:
    imp = np.asarray(model.feature_importances_, dtype=float)
    return (pd.DataFrame({"feature": feature_names, "importance": imp, "std": 0.0})
            .sort_values("importance", ascending=False, ignore_index=True))


def permutation_feature_importance(model, X, y, n_repeats: int = 10, random_state: int = 42) -> pd.DataFrame:
    """Permutation importance: белгіні араластырғанда RMSE қаншалықты нашарлайды."""
    res = permutation_importance(
        model, X, y, n_repeats=n_repeats, random_state=random_state,
        scoring="neg_root_mean_squared_error", n_jobs=1,
    )
    return (pd.DataFrame({
        "feature": list(X.columns),
        "importance": res.importances_mean,
        "std": res.importances_std,
    }).sort_values("importance", ascending=False, ignore_index=True))
