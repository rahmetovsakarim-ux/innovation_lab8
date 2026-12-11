"""Экспорт: CSV, JSON, Markdown/TXT есеп және PNG графиктер."""
from __future__ import annotations

import io
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from evaluation import ranking_table, residuals  # noqa: E402
from insights import insights_markdown  # noqa: E402
from utils import fmt, fmt_seconds, to_json  # noqa: E402

CSV_ENCODING = "utf-8-sig"  # Excel (Windows) қазақ әріптерін дұрыс ашуы үшін


def metrics_frame(exp: dict[str, Any]) -> pd.DataFrame:
    df = ranking_table(exp["results"])
    params = {n: r.get("params", "") for n, r in exp["results"].items()}
    df["Параметрлер"] = df["Модель"].map(params)
    return df.drop(columns=["status", "error"])


def metrics_csv(exp: dict[str, Any]) -> bytes:
    return metrics_frame(exp).to_csv(index=False).encode(CSV_ENCODING)


def predictions_frame(exp: dict[str, Any]) -> pd.DataFrame:
    y = np.asarray(exp["y_test"], dtype=float)
    df = pd.DataFrame({"row_index": exp["test_index"], "y_true": y})
    for name, r in exp["results"].items():
        if r.get("status") == "ok":
            df[f"pred_{name}"] = r["predictions"]
            df[f"residual_{name}"] = residuals(y, r["predictions"])
    return df


def predictions_csv(exp: dict[str, Any]) -> bytes:
    return predictions_frame(exp).to_csv(index=False).encode(CSV_ENCODING)


def params_json(exp: dict[str, Any]) -> bytes:
    payload = {
        "id": exp["id"], "timestamp": exp["timestamp"], "dataset": exp["dataset"],
        "config": exp["config"], "n_train": exp["n_train"], "n_test": exp["n_test"],
        "model_params": {n: r.get("params") for n, r in exp["results"].items()},
    }
    return to_json(payload).encode("utf-8")


def report_markdown(exp: dict[str, Any]) -> str:
    df = metrics_frame(exp)
    cfg = exp["config"]
    lines = [
        "# Ensemble AI Lab — эксперимент есебі",
        "",
        f"- **Эксперимент ID:** {exp['id']}",
        f"- **Уақыты:** {exp['timestamp']}",
        f"- **Деректер жиыны:** {exp['dataset']}",
        f"- **Бөлініс:** оқыту {exp['n_train']} / тест {exp['n_test']} "
        f"(test_size={cfg['test_size']}, random_state={cfg['random_state']})",
        f"- **Орындалу уақыты:** {fmt_seconds(exp['runtime'])}",
        f"- **Ең төмен RMSE:** {exp['best_model'] or '—'}",
        "",
        "## Модельдер рейтингі (RMSE бойынша)",
        "",
        "| Орын | Модель | RMSE | MAE | R² | Оқыту уақыты | Параметрлер |",
        "|---|---|---|---|---|---|---|",
    ]
    for _, r in df.iterrows():
        if r["Статус"] == "Қате":
            lines.append(f"| — | {r['Модель']} | қате | | | | {r['Параметрлер']} |")
        else:
            lines.append(f"| {int(r['Орын'])} | {r['Модель']} | {fmt(r['RMSE'])} | {fmt(r['MAE'])} | "
                         f"{fmt(r['R²'], 3)} | {fmt_seconds(r['Оқыту уақыты, с'])} | {r['Параметрлер']} |")
    if exp.get("cv"):
        lines += ["", f"## Кросс-валидация ({exp['cv']['n_splits']}-fold, оқыту жиынында)", "",
                  "| Модель | CV RMSE орт. | std |", "|---|---|---|"]
        for n, s in exp["cv"]["scores"].items():
            lines.append(f"| {n} | {fmt(s['mean'])} | {fmt(s['std'])} |")
    lines += ["", "## AI Experiment Insights", "", insights_markdown(exp),
              "---", "*Ескерту: бұл регрессия есебі; нәтижелер медициналық диагноз емес.*"]
    return "\n".join(lines)


def report_txt(exp: dict[str, Any]) -> str:
    md = report_markdown(exp)
    return md.replace("**", "").replace("### ", "").replace("## ", "").replace("# ", "")


def metrics_png(exp: dict[str, Any], dark: bool = False) -> bytes:
    """Үш метриканың PNG графигі (Matplotlib — қосымша тәуелділіксіз әрдайым жұмыс істейді)."""
    df = ranking_table(exp["results"])
    df = df[df["status"] == "ok"]
    bg, fg, grid = ("#0f1422", "#e6e9f2", "#2a3145") if dark else ("#ffffff", "#1b2233", "#e3e7ef")
    accent, neutral = "#3b82f6", ("#4b5568" if dark else "#b8c0cf")
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), facecolor=bg)
    for ax, col, title, best_fn in [
        (axes[0], "RMSE", "RMSE (төмен — жақсы)", "min"),
        (axes[1], "MAE", "MAE (төмен — жақсы)", "min"),
        (axes[2], "R²", "R² (жоғары — жақсы)", "max"),
    ]:
        vals = df[col].to_numpy()
        best = vals.argmin() if best_fn == "min" else vals.argmax()
        colors = [accent if i == best else neutral for i in range(len(vals))]
        ax.set_facecolor(bg)
        ax.bar(df["Модель"], vals, color=colors, zorder=3)
        ax.axhline(0, color=fg, lw=0.8)
        ax.set_title(title, color=fg, fontsize=12, loc="left")
        ax.tick_params(colors=fg, labelsize=9)
        ax.set_xticks(range(len(vals)), df["Модель"], rotation=20, ha="right")
        ax.grid(axis="y", color=grid, zorder=0)
        for s in ax.spines.values():
            s.set_visible(False)
        for i, v in enumerate(vals):
            ax.text(i, v, f"{v:.3f}" if col == "R²" else f"{v:.2f}", ha="center",
                    va="bottom" if v >= 0 else "top", color=fg, fontsize=9)
    fig.suptitle(f"Модельдерді салыстыру — эксперимент {exp['id']} (шкала нөлден басталады)",
                 color=fg, fontsize=13, x=0.01, ha="left")
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=160, facecolor=bg)
    plt.close(fig)
    return buf.getvalue()


def plotly_png(fig) -> bytes | None:
    """Plotly → PNG Kaleido арқылы. Kaleido немесе Chrome жоқ болса None қайтарады."""
    try:
        return fig.to_image(format="png", scale=2, width=1200, height=650)
    except Exception:
        return None
