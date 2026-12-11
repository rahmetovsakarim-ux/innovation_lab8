"""Эксперимент тарихын JSON файлда сақтау (тек жинақы метрикалар мен параметрлер)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

DEFAULT_PATH = Path(__file__).parent / "data" / "history.json"
MAX_RECORDS = 50


class History:
    def __init__(self, path: Path | str = DEFAULT_PATH, max_records: int = MAX_RECORDS):
        self.path = Path(path)
        self.max_records = max_records

    def load(self) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            return data if isinstance(data, list) else []
        except (json.JSONDecodeError, OSError):
            return []  # бүлінген файл қосымшаны құлатпайды

    def add(self, record: dict[str, Any]) -> None:
        records = [r for r in self.load() if r.get("id") != record.get("id")]
        records.append(record)
        records = records[-self.max_records:]
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(records, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
        tmp.replace(self.path)

    def get(self, exp_id: str) -> dict[str, Any] | None:
        return next((r for r in self.load() if r.get("id") == exp_id), None)

    def clear(self) -> None:
        if self.path.exists():
            self.path.unlink()


def history_table(records: list[dict[str, Any]]) -> pd.DataFrame:
    rows = []
    for r in reversed(records):
        best = r.get("best_model")
        bm = r["metrics"].get(best, {}) if best else {}
        rows.append({
            "ID": r["id"],
            "Уақыты": r["timestamp"],
            "Атауы": r.get("label") or "—",
            "Тест үлесі": r["config"]["test_size"],
            "Random state": r["config"]["random_state"],
            "Модельдер": len(r["metrics"]),
            "Ең жақсы модель": best or "—",
            "RMSE": bm.get("RMSE"),
            "MAE": bm.get("MAE"),
            "R²": bm.get("R2"),
            "Орындалу уақыты, с": round(r["runtime"], 2),
        })
    return pd.DataFrame(rows)


def compare_records(a: dict[str, Any], b: dict[str, Any]) -> pd.DataFrame:
    """Екі эксперименттің ортақ модельдері бойынша метрикалар айырмасы (B − A)."""
    rows = []
    for name in a["metrics"]:
        if name not in b["metrics"]:
            continue
        ma, mb = a["metrics"][name], b["metrics"][name]
        if ma.get("status") != "ok" or mb.get("status") != "ok":
            continue
        rows.append({
            "Модель": name,
            "RMSE A": ma["RMSE"], "RMSE B": mb["RMSE"], "ΔRMSE": mb["RMSE"] - ma["RMSE"],
            "MAE A": ma["MAE"], "MAE B": mb["MAE"], "ΔMAE": mb["MAE"] - ma["MAE"],
            "R² A": ma["R2"], "R² B": mb["R2"], "ΔR²": mb["R2"] - ma["R2"],
        })
    return pd.DataFrame(rows)


def config_diff(a: dict[str, Any], b: dict[str, Any]) -> list[tuple[str, Any, Any]]:
    diffs = []

    def walk(x, y, prefix=""):
        for k in sorted(set(x) | set(y)):
            vx, vy = x.get(k), y.get(k)
            key = f"{prefix}{k}"
            if isinstance(vx, dict) and isinstance(vy, dict):
                walk(vx, vy, key + ".")
            elif vx != vy:
                diffs.append((key, vx, vy))

    walk(a["config"], b["config"])
    return diffs
