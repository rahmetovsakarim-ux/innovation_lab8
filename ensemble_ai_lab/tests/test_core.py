"""Негізгі функцияларға арналған тесттер. Іске қосу: pytest -q"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data_loader import load_data, split_data  # noqa: E402
from evaluation import compute_metrics, ranking_table, residuals  # noqa: E402
from experiments import experiment_summary, run_cross_validation, run_experiment  # noqa: E402
from history import History, compare_records, config_diff, history_table  # noqa: E402
from insights import generate_insights  # noqa: E402
from models import build_models  # noqa: E402
from optimization import run_search  # noqa: E402
from report import metrics_csv, metrics_png, params_json, predictions_csv, report_markdown  # noqa: E402
from utils import ALL_MODELS, CORE_MODELS, default_config, validate_config  # noqa: E402


@pytest.fixture(scope="module")
def exp():
    return run_experiment(default_config())


# 1. Деректер дұрыс жүктеледі
def test_data_loads():
    X, y = load_data()
    assert X.shape == (442, 10)
    assert len(y) == 442
    assert not X.isna().any().any()
    assert y.min() >= 25 and y.max() <= 346  # сандық прогрессия, бинарлық емес
    assert y.nunique() > 2


def test_split_80_20():
    s = split_data(0.2, 42)
    assert len(s.y_train) == 353 and len(s.y_test) == 89
    assert set(s.X_train.index).isdisjoint(set(s.X_test.index))


# 2. Барлық негізгі модельдер оқытылады
def test_all_models_train(exp):
    for name in ALL_MODELS:
        assert exp["results"][name]["status"] == "ok", exp["results"][name].get("error")
    for name in CORE_MODELS:
        assert name in exp["_models"]


def test_lab_default_params():
    m = build_models(default_config())
    assert m["Bagging"].n_estimators == 10 and m["Bagging"].estimator.max_depth == 5
    gb = m["Gradient Boosting"]
    assert (gb.n_estimators, gb.learning_rate, gb.max_depth) == (100, 0.1, 3)
    st = m["Stacking"]
    assert st.estimators[0][1].max_depth == 4
    assert st.estimators[1][1].named_steps["svr"].kernel == "rbf"
    assert type(st.final_estimator).__name__ == "RidgeCV"


# 3. Болжамдар бос емес және дұрыс өлшемде
def test_predictions_shape(exp):
    for r in exp["results"].values():
        assert len(r["predictions"]) == exp["n_test"] == 89
        assert np.all(np.isfinite(r["predictions"]))


# 4–5. RMSE, MAE теріс емес; R² теріс болуы мүмкін
def test_metrics_math():
    y = np.array([1.0, 2.0, 3.0, 4.0])
    m = compute_metrics(y, y)
    assert m["RMSE"] == 0 and m["MAE"] == 0 and m["R2"] == 1
    bad = compute_metrics(y, np.array([10.0, -5.0, 8.0, 0.0]))
    assert bad["RMSE"] >= 0 and bad["MAE"] >= 0
    assert bad["R2"] < 0  # теріс R² өзгертілмейді
    assert bad["RMSE"] >= bad["MAE"]


def test_metrics_nonnegative(exp):
    for r in exp["results"].values():
        assert r["RMSE"] >= 0 and r["MAE"] >= 0 and r["R2"] <= 1


def test_residual_sign():
    assert residuals([10.0], [7.0])[0] == 3.0


# 6. Барлық модель бірдей тест жиынында
def test_same_test_set(exp):
    s = split_data(0.2, 42)
    assert exp["test_index"] == s.test_index.tolist()
    from sklearn.metrics import mean_squared_error
    for r in exp["results"].values():
        assert np.isclose(r["RMSE"], np.sqrt(mean_squared_error(s.y_test, r["predictions"])))


def test_ranking_sorted(exp):
    rank = ranking_table(exp["results"])
    assert list(rank["RMSE"]) == sorted(rank["RMSE"])
    assert rank.iloc[0]["Модель"] == exp["best_model"]
    assert rank.iloc[0]["Статус"] == "Ең жақсы"


def test_reproducible():
    a = run_experiment({**default_config(), "models": ["Gradient Boosting"]})
    b = run_experiment({**default_config(), "models": ["Gradient Boosting"]})
    assert a["results"]["Gradient Boosting"]["RMSE"] == b["results"]["Gradient Boosting"]["RMSE"]


# 8, 11. Параметрлер өзгереді; қате параметрлер өңделеді
def test_custom_config():
    cfg = default_config()
    cfg.update(test_size=0.3, models=["Bagging", "Stacking"])
    cfg["bagging"]["n_estimators"] = 25
    e = run_experiment(cfg)
    assert set(e["results"]) == {"Bagging", "Stacking"}
    assert e["n_test"] == 133
    assert e["_models"]["Bagging"].n_estimators == 25


def test_invalid_config():
    cfg = default_config()
    cfg["test_size"] = 0.9
    cfg["models"] = []
    cfg["boosting"]["learning_rate"] = 5
    errs = validate_config(cfg)
    assert len(errs) >= 3
    with pytest.raises(ValueError):
        run_experiment(cfg)


def test_cross_validation():
    cv = run_cross_validation(default_config(), ["Bagging", "Decision Tree"], n_splits=3)
    for s in cv["scores"].values():
        assert len(s["folds"]) == 3 and all(v > 0 for v in s["folds"])


def test_optimization_small():
    res = run_search(default_config(), "Stacking", method="random", n_iter=2, cv=3)
    assert res["n_candidates"] == 2
    assert res["after"]["test"]["RMSE"] > 0
    assert set(res["best_params"]) == {"dt__max_depth", "svr__svr__C"}


# 7. Қорытынды нақты метрикаларға негізделеді
def test_insights_use_real_best(exp):
    ins = generate_insights(exp)
    assert exp["best_model"] in ins["summary"][0]
    assert f"{exp['results'][exp['best_model']]['RMSE']:.2f}" in ins["summary"][0]


# 9. Экспорт файлдары
def test_exports(exp):
    import io
    m = pd.read_csv(io.BytesIO(metrics_csv(exp)), encoding="utf-8-sig")
    assert len(m) == 5 and np.isclose(m.loc[0, "RMSE"], exp["results"][exp["best_model"]]["RMSE"])
    p = pd.read_csv(io.BytesIO(predictions_csv(exp)), encoding="utf-8-sig")
    assert len(p) == 89 and "pred_Stacking" in p.columns
    assert b'"random_state": 42' in params_json(exp)
    assert exp["best_model"] in report_markdown(exp)
    assert metrics_png(exp)[:8] == b"\x89PNG\r\n\x1a\n"


# 10. Тарих сақталады
def test_history(tmp_path, exp):
    h = History(tmp_path / "h.json", max_records=3)
    assert h.load() == []
    s1 = experiment_summary(exp)
    h.add(s1)
    cfg = default_config()
    cfg["random_state"] = 7
    s2 = experiment_summary(run_experiment({**cfg, "models": ["Bagging", "Gradient Boosting"]}))
    h.add(s2)
    assert len(h.load()) == 2 and h.get(s1["id"])["best_model"] == exp["best_model"]
    assert len(history_table(h.load())) == 2
    cmp = compare_records(s1, s2)
    assert set(cmp["Модель"]) == {"Bagging", "Gradient Boosting"}
    assert ("random_state", 42, 7) in config_diff(s1, s2)
    for i in range(5):
        h.add({**s1, "id": f"x{i}"})
    assert len(h.load()) == 3
    (tmp_path / "h.json").write_text("{бүлінген", encoding="utf-8")
    assert h.load() == []
