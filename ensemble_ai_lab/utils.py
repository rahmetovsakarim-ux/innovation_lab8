"""Көмекші функциялар: конфигурация, валидация, форматтау."""
from __future__ import annotations

import copy
import json
from datetime import datetime
from typing import Any

# Модельдердің ішкі кілттері және көрсетілетін атаулары
CORE_MODELS = ["Bagging", "Gradient Boosting", "Stacking"]
EXTRA_MODELS = ["Decision Tree", "Random Forest"]
ALL_MODELS = CORE_MODELS + EXTRA_MODELS

MODEL_DESCRIPTIONS = {
    "Bagging": "Bootstrap үлгілерде оқытылған шешімдер ағаштарының болжамын орташалайды. Дисперсияны азайтады.",
    "Gradient Boosting": "Ағаштарды реттік түрде қосып, әр қадамда алдыңғы қалдықтарды түзетеді.",
    "Stacking": "Decision Tree және SVR болжамдарын RidgeCV мета-моделі біріктіреді.",
    "Decision Tree": "Жалғыз шешімдер ағашы — салыстыруға арналған базалық модель.",
    "Random Forest": "Bagging + әр бөліністе белгілердің кездейсоқ ішкі жиыны. Қосымша ансамбль.",
}

METRIC_DESCRIPTIONS = {
    "RMSE": "Орташа квадраттық қатенің түбірі. Үлкен қателерді күштірек жазалайды. Неғұрлым төмен болса, соғұрлым жақсы.",
    "MAE": "Орташа абсолюттік қате — болжам нақты мәннен орта есеппен қанша бірлікке ауытқиды. Төмен болғаны жақсы.",
    "R²": "Детерминация коэффициенті — мақсатты айнымалы дисперсиясының модель түсіндірген үлесі. 1-ге жақын болғаны жақсы; теріс болуы мүмкін.",
}

# Зертханалық жұмыстағы бастапқы параметрлер
DEFAULT_CONFIG: dict[str, Any] = {
    "test_size": 0.2,
    "random_state": 42,
    "models": list(ALL_MODELS),
    "bagging": {"n_estimators": 10, "max_depth": 5},
    "boosting": {"n_estimators": 100, "learning_rate": 0.1, "max_depth": 3},
    "stacking": {"dt_max_depth": 4, "svr_c": 1.0},
    "tree": {"max_depth": 5},
    "forest": {"n_estimators": 200, "max_depth": 0, "min_samples_leaf": 1},
}

LIMITS = {
    "test_size": (0.1, 0.5),
    "n_estimators": (1, 1000),
    "max_depth": (1, 30),
    "learning_rate": (0.001, 1.0),
    "svr_c": (0.01, 1000.0),
    "min_samples_leaf": (1, 50),
}


def default_config() -> dict[str, Any]:
    return copy.deepcopy(DEFAULT_CONFIG)


def _check_range(errors: list[str], value: Any, key: str, label: str, integer: bool = False) -> None:
    lo, hi = LIMITS[key]
    try:
        v = float(value)
    except (TypeError, ValueError):
        errors.append(f"«{label}» сан болуы керек.")
        return
    if integer and int(v) != v:
        errors.append(f"«{label}» бүтін сан болуы керек.")
    if not (lo <= v <= hi):
        errors.append(f"«{label}» мәні {lo}–{hi} аралығында болуы керек (берілгені: {value}).")


def validate_config(cfg: dict[str, Any]) -> list[str]:
    """Конфигурацияны тексеріп, қазақша қате хабарламаларының тізімін қайтарады."""
    errors: list[str] = []
    _check_range(errors, cfg.get("test_size"), "test_size", "Тест үлесі")
    rs = cfg.get("random_state")
    if not isinstance(rs, int) or rs < 0:
        errors.append("«Random state» теріс емес бүтін сан болуы керек.")

    models = cfg.get("models") or []
    if not models:
        errors.append("Кемінде бір модель таңдаңыз.")
    unknown = [m for m in models if m not in ALL_MODELS]
    if unknown:
        errors.append(f"Белгісіз модель: {', '.join(unknown)}.")

    b, g, s = cfg["bagging"], cfg["boosting"], cfg["stacking"]
    _check_range(errors, b["n_estimators"], "n_estimators", "Bagging: ағаштар саны", integer=True)
    _check_range(errors, b["max_depth"], "max_depth", "Bagging: ағаш тереңдігі", integer=True)
    _check_range(errors, g["n_estimators"], "n_estimators", "Boosting: итерациялар саны", integer=True)
    _check_range(errors, g["learning_rate"], "learning_rate", "Boosting: learning rate")
    _check_range(errors, g["max_depth"], "max_depth", "Boosting: ағаш тереңдігі", integer=True)
    _check_range(errors, s["dt_max_depth"], "max_depth", "Stacking: ағаш тереңдігі", integer=True)
    _check_range(errors, s["svr_c"], "svr_c", "Stacking: SVR C параметрі")
    _check_range(errors, cfg["tree"]["max_depth"], "max_depth", "Decision Tree: тереңдік", integer=True)
    f = cfg["forest"]
    _check_range(errors, f["n_estimators"], "n_estimators", "Random Forest: ағаштар саны", integer=True)
    if f["max_depth"] != 0:  # 0 = шектеусіз
        _check_range(errors, f["max_depth"], "max_depth", "Random Forest: тереңдік", integer=True)
    _check_range(errors, f["min_samples_leaf"], "min_samples_leaf", "Random Forest: жапырақтағы мин. үлгі", integer=True)
    return errors


def now_str() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def fmt(value: float | None, digits: int = 2) -> str:
    if value is None:
        return "—"
    return f"{value:,.{digits}f}".replace(",", " ")


def fmt_seconds(sec: float) -> str:
    if sec < 1:
        return f"{sec * 1000:.0f} мс"
    if sec < 60:
        return f"{sec:.2f} с"
    return f"{int(sec // 60)} мин {sec % 60:.0f} с"


def to_json(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, indent=2, default=str)
