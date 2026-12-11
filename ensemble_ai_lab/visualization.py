"""Plotly графиктері — бірыңғай dark/light тақырыбымен."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from evaluation import ranking_table, residuals

THEMES: dict[str, dict[str, str]] = {
    "dark": {
        "bg": "rgba(0,0,0,0)", "paper": "rgba(0,0,0,0)", "text": "#E6E9F2", "muted": "#8E97AD",
        "grid": "rgba(148,163,184,0.12)", "zero": "rgba(226,232,240,0.45)",
        "accent": "#3B82F6", "accent2": "#22D3EE", "violet": "#8B5CF6", "good": "#22C55E",
        "neutral": "#475569", "warn": "#F59E0B", "bad": "#F43F5E", "hover_bg": "#111827",
    },
    "light": {
        "bg": "rgba(0,0,0,0)", "paper": "rgba(0,0,0,0)", "text": "#1B2233", "muted": "#5B6478",
        "grid": "rgba(15,23,42,0.08)", "zero": "rgba(15,23,42,0.45)",
        "accent": "#2563EB", "accent2": "#0891B2", "violet": "#7C3AED", "good": "#16A34A",
        "neutral": "#B8C0CF", "warn": "#D97706", "bad": "#E11D48", "hover_bg": "#FFFFFF",
    },
}

# PNG жүктеу батырмасы әр графиктің құралдар панелінде (браузерде, қосымша тәуелділіксіз)
PLOTLY_CONFIG = {
    "displaylogo": False,
    "modeBarButtonsToRemove": ["lasso2d", "select2d", "autoScale2d"],
    "toImageButtonOptions": {"format": "png", "scale": 2, "filename": "ensemble_ai_lab_chart"},
}


def _base(fig: go.Figure, t: dict[str, str], title: str = "", height: int = 380,
          subtitle: str = "") -> go.Figure:
    full_title = f"<b>{title}</b>" + (f"<br><span style='font-size:12px;color:{t['muted']}'>{subtitle}</span>"
                                       if subtitle else "")
    fig.update_layout(
        title=dict(text=full_title, x=0, xanchor="left", font=dict(size=15, color=t["text"])),
        height=height,
        paper_bgcolor=t["paper"], plot_bgcolor=t["bg"],
        font=dict(family="Inter, Segoe UI, sans-serif", size=12, color=t["text"]),
        margin=dict(l=10, r=20, t=70 if subtitle else 50, b=10),
        hoverlabel=dict(bgcolor=t["hover_bg"], bordercolor=t["accent"], font=dict(color=t["text"])),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=1, xanchor="right",
                    bgcolor="rgba(0,0,0,0)"),
        transition=dict(duration=300, easing="cubic-in-out"),
    )
    fig.update_xaxes(gridcolor=t["grid"], zerolinecolor=t["zero"], linecolor=t["grid"],
                     tickfont=dict(color=t["muted"]), title_font=dict(color=t["muted"]), automargin=True)
    fig.update_yaxes(gridcolor=t["grid"], zerolinecolor=t["zero"], linecolor=t["grid"],
                     tickfont=dict(color=t["muted"]), title_font=dict(color=t["muted"]), automargin=True)
    return fig


def _ok_rank(exp: dict[str, Any]) -> pd.DataFrame:
    df = ranking_table(exp["results"])
    return df[df["status"] == "ok"].reset_index(drop=True)


# ---------- Метрикалар ----------
def metric_bar(exp: dict[str, Any], metric: str, t: dict[str, str], height: int = 340) -> go.Figure:
    """metric: 'RMSE' | 'MAE' | 'R²'. Шкала нөлден басталады — айырма асыра көрсетілмейді."""
    df = _ok_rank(exp)
    higher_better = metric == "R²"
    df = df.sort_values(metric, ascending=not higher_better)
    best_idx = df[metric].idxmax() if higher_better else df[metric].idxmin()
    colors = [t["accent"] if i == best_idx else t["neutral"] for i in df.index]
    digits = 3 if metric == "R²" else 2
    fig = go.Figure(go.Bar(
        x=df[metric], y=df["Модель"], orientation="h", marker=dict(color=colors, cornerradius=6),
        text=[f"{v:.{digits}f}" for v in df[metric]], textposition="outside", cliponaxis=False,
        textfont=dict(color=t["text"]),
        hovertemplate=f"<b>%{{y}}</b><br>{metric}: %{{x:.{digits + 2}f}}<extra></extra>",
    ))
    sub = {"RMSE": "Төмен мән — жақсы · шкала нөлден басталады",
           "MAE": "Төмен мән — жақсы · шкала нөлден басталады",
           "R²": "Жоғары мән — әдетте жақсы · 0 сызығы көрсетілген, теріс мәндер мүмкін"}[metric]
    fig = _base(fig, t, f"{metric} салыстыру", height, sub)
    fig.update_yaxes(autorange="reversed", showgrid=False)
    if higher_better:
        vmin, vmax = float(df[metric].min()), float(df[metric].max())
        span = max(abs(vmin), abs(vmax), 0.05)
        lo = min(0.0, vmin - 0.25 * span)
        hi = max(0.0, vmax) + 0.25 * span
        fig.update_xaxes(range=[lo, hi], zeroline=True, zerolinewidth=1.5)
    else:
        fig.update_xaxes(range=[0, float(df[metric].max()) * 1.15], rangemode="tozero")
    return fig


def mini_rmse_chart(exp: dict[str, Any], t: dict[str, str]) -> go.Figure:
    fig = metric_bar(exp, "RMSE", t, height=250)
    fig.update_layout(title=None, margin=dict(l=10, r=20, t=10, b=10))
    return fig


# ---------- Болжамдар ----------
def actual_vs_predicted(exp: dict[str, Any], model: str, t: dict[str, str]) -> go.Figure:
    y = np.asarray(exp["y_test"], dtype=float)
    p = np.asarray(exp["results"][model]["predictions"], dtype=float)
    r = residuals(y, p)
    lo, hi = float(min(y.min(), p.min())) - 10, float(max(y.max(), p.max())) + 10
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=[lo, hi], y=[lo, hi], mode="lines", name="Идеал болжам (y = x)",
                             line=dict(color=t["muted"], dash="dash", width=1.5), hoverinfo="skip"))
    fig.add_trace(go.Scatter(
        x=y, y=p, mode="markers", name=model,
        marker=dict(size=9, color=np.abs(r), colorscale=[[0, t["accent2"]], [0.5, t["accent"]], [1, t["violet"]]],
                    line=dict(width=0.5, color="rgba(255,255,255,0.35)"), opacity=0.9,
                    colorbar=dict(title=dict(text="|қалдық|", font=dict(color=t["muted"])),
                                  tickfont=dict(color=t["muted"]), thickness=10, outlinewidth=0)),
        customdata=np.column_stack([r, exp["test_index"]]),
        hovertemplate="Жол №%{customdata[1]}<br>Нақты: <b>%{x:.1f}</b><br>Болжам: <b>%{y:.1f}</b>"
                      "<br>Қалдық: %{customdata[0]:+.1f}<extra></extra>",
    ))
    fig = _base(fig, t, f"Нақты және болжанған мәндер — {model}", 460,
                "Нүктелер диагональға неғұрлым жақын болса, болжам соғұрлым дәл")
    fig.update_xaxes(title="Нақты мән", range=[lo, hi])
    fig.update_yaxes(title="Болжанған мән", range=[lo, hi], scaleanchor="x", scaleratio=1)
    return fig


def residual_histogram(exp: dict[str, Any], model: str, t: dict[str, str]) -> go.Figure:
    y = np.asarray(exp["y_test"], dtype=float)
    r = residuals(y, exp["results"][model]["predictions"])
    fig = go.Figure(go.Histogram(
        x=r, nbinsx=20, marker=dict(color=t["accent"], line=dict(color=t["paper"], width=1)), opacity=0.9,
        hovertemplate="Қалдық аралығы: %{x}<br>Саны: %{y}<extra></extra>", name="Қалдықтар"))
    fig.add_vline(x=0, line=dict(color=t["good"], width=2), annotation_text="нөлдік қате",
                  annotation_font_color=t["good"])
    fig.add_vline(x=float(r.mean()), line=dict(color=t["warn"], width=1.5, dash="dot"),
                  annotation_text=f"орташа {r.mean():+.1f}", annotation_position="top left",
                  annotation_font_color=t["warn"])
    fig = _base(fig, t, f"Қателердің таралуы — {model}", 380, "residual = y_true − y_pred")
    fig.update_xaxes(title="Қалдық")
    fig.update_yaxes(title="Жазбалар саны")
    return fig


def residual_vs_predicted(exp: dict[str, Any], model: str, t: dict[str, str]) -> go.Figure:
    y = np.asarray(exp["y_test"], dtype=float)
    p = np.asarray(exp["results"][model]["predictions"], dtype=float)
    r = residuals(y, p)
    sd = float(r.std(ddof=1))
    large = np.abs(r) > 2 * sd
    fig = go.Figure()
    fig.add_hrect(y0=-2 * sd, y1=2 * sd, fillcolor=t["accent"], opacity=0.06, line_width=0)
    fig.add_hline(y=0, line=dict(color=t["zero"], width=1.5))
    for mask, name, color in [(~large, "Қалыпты қалдық", t["accent2"]), (large, "|қалдық| > 2σ", t["bad"])]:
        if mask.any():
            fig.add_trace(go.Scatter(
                x=p[mask], y=r[mask], mode="markers", name=name,
                marker=dict(size=9, color=color, opacity=0.85, line=dict(width=0.5, color="rgba(255,255,255,0.3)")),
                customdata=y[mask],
                hovertemplate="Болжам: %{x:.1f}<br>Нақты: %{customdata:.1f}<br>Қалдық: %{y:+.1f}<extra></extra>"))
    fig = _base(fig, t, f"Residual Analysis — {model}", 380,
                "Көлеңкелі жолақ ±2σ. Қалдықтар нөл айналасында ретсіз шашыраса, айқын жүйелі қате байқалмайды")
    fig.update_xaxes(title="Болжанған мән")
    fig.update_yaxes(title="Қалдық")
    return fig


# ---------- Маңыздылық және CV ----------
def importance_chart(imp: pd.DataFrame, title: str, t: dict[str, str], descriptions: dict | None = None,
                     xlabel: str = "Маңыздылық") -> go.Figure:
    df = imp.sort_values("importance", ascending=True)
    labels = [f"{f} · {descriptions[f]}" if descriptions and f in descriptions else f for f in df["feature"]]
    n = len(df)
    colors = [t["accent"] if i >= n - 3 else t["neutral"] for i in range(n)]
    err = dict(type="data", array=df["std"], color=t["muted"], thickness=1) if df["std"].abs().sum() > 0 else None
    fig = go.Figure(go.Bar(
        x=df["importance"], y=labels, orientation="h", marker=dict(color=colors, cornerradius=4), error_x=err,
        hovertemplate="<b>%{y}</b><br>" + xlabel + ": %{x:.4f}<extra></extra>"))
    fig = _base(fig, t, title, max(360, 34 * n + 80))
    fig.update_xaxes(title=xlabel, zeroline=True)
    fig.update_yaxes(showgrid=False)
    return fig


def cv_boxplot(cv: dict[str, Any], t: dict[str, str]) -> go.Figure:
    palette = [t["accent"], t["accent2"], t["violet"], t["good"], t["warn"]]
    fig = go.Figure()
    order = sorted(cv["scores"], key=lambda n: cv["scores"][n]["mean"])
    for i, name in enumerate(order):
        s = cv["scores"][name]
        fig.add_trace(go.Box(
            y=s["folds"], name=name, boxpoints="all", jitter=0.35, pointpos=0, boxmean=True,
            marker=dict(color=palette[i % len(palette)], size=7), line=dict(width=1.5),
            hovertemplate=f"<b>{name}</b><br>Fold RMSE: %{{y:.2f}}<extra></extra>"))
    fig = _base(fig, t, f"Кросс-валидация: {cv['n_splits']}-fold RMSE", 420,
                "Тек оқыту жиынында · пунктир — орташа мән · қорап неғұрлым тар болса, модель тұрақтырақ")
    fig.update_layout(showlegend=False)
    fig.update_yaxes(title="RMSE (төмен — жақсы)")
    return fig


# ---------- Деректерді зерттеу ----------
def histogram(series: pd.Series, title: str, t: dict[str, str], color_key: str = "accent",
              xlabel: str = "") -> go.Figure:
    fig = go.Figure(go.Histogram(x=series, nbinsx=30, marker=dict(color=t[color_key],
                                 line=dict(color=t["paper"], width=1)), opacity=0.9,
                                 hovertemplate="Аралық: %{x}<br>Саны: %{y}<extra></extra>"))
    fig.add_vline(x=float(series.mean()), line=dict(color=t["warn"], dash="dot"),
                  annotation_text=f"орташа {series.mean():.3g}", annotation_font_color=t["warn"])
    fig = _base(fig, t, title, 340)
    fig.update_xaxes(title=xlabel or series.name)
    fig.update_yaxes(title="Жазбалар саны")
    return fig


def correlation_heatmap(df: pd.DataFrame, t: dict[str, str]) -> go.Figure:
    corr = df.corr(numeric_only=True)
    fig = go.Figure(go.Heatmap(
        z=corr.values, x=corr.columns, y=corr.index, zmin=-1, zmax=1,
        colorscale=[[0, t["bad"]], [0.5, "rgba(148,163,184,0.15)"], [1, t["accent"]]],
        text=np.round(corr.values, 2), texttemplate="%{text}", textfont=dict(size=10),
        hovertemplate="%{y} × %{x}<br>Пирсон r = %{z:.3f}<extra></extra>",
        colorbar=dict(thickness=10, outlinewidth=0, tickfont=dict(color=t["muted"]))))
    fig = _base(fig, t, "Корреляциялық матрица (Пирсон)", 560)
    fig.update_yaxes(autorange="reversed", showgrid=False)
    fig.update_xaxes(showgrid=False)
    return fig


def target_correlation(df: pd.DataFrame, target: str, t: dict[str, str]) -> go.Figure:
    c = df.corr(numeric_only=True)[target].drop(target).sort_values()
    fig = go.Figure(go.Bar(x=c.values, y=c.index, orientation="h",
                           marker=dict(color=[t["accent"] if v > 0 else t["bad"] for v in c.values], cornerradius=4),
                           hovertemplate="%{y}: r = %{x:.3f}<extra></extra>"))
    fig = _base(fig, t, "Белгілердің мақсатты айнымалымен корреляциясы", 380,
                "Корреляция себеп-салдарды білдірмейді")
    fig.update_xaxes(range=[-1, 1], title="Пирсон r", zeroline=True)
    return fig


def history_trend(table: pd.DataFrame, t: dict[str, str]) -> go.Figure:
    df = table.iloc[::-1]
    fig = go.Figure(go.Scatter(
        x=df["Уақыты"], y=df["RMSE"], mode="lines+markers", line=dict(color=t["accent"], width=2),
        marker=dict(size=9, color=t["accent2"]), customdata=df[["ID", "Ең жақсы модель"]],
        hovertemplate="%{x}<br>ID %{customdata[0]} · %{customdata[1]}<br>RMSE: %{y:.2f}<extra></extra>"))
    fig = _base(fig, t, "Эксперименттер бойынша ең жақсы RMSE", 300,
                "Әр эксперименттің тест жиыны бөлініс параметрлеріне тәуелді — тікелей салыстыру шартты")
    fig.update_yaxes(title="RMSE", rangemode="tozero")
    return fig


def compare_bar(cmp: pd.DataFrame, t: dict[str, str]) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Bar(x=cmp["Модель"], y=cmp["RMSE A"], name="A", marker=dict(color=t["neutral"], cornerradius=4),
                         hovertemplate="%{x}<br>A RMSE: %{y:.2f}<extra></extra>"))
    fig.add_trace(go.Bar(x=cmp["Модель"], y=cmp["RMSE B"], name="B", marker=dict(color=t["accent"], cornerradius=4),
                         hovertemplate="%{x}<br>B RMSE: %{y:.2f}<extra></extra>"))
    fig = _base(fig, t, "Екі экспериментті салыстыру — RMSE", 360, "Шкала нөлден басталады")
    fig.update_layout(barmode="group")
    fig.update_yaxes(rangemode="tozero", title="RMSE")
    return fig


def optimization_compare(res: dict[str, Any], t: dict[str, str]) -> go.Figure:
    cats = ["CV RMSE (оқыту)", "Тест RMSE"]
    before = [res["before"]["cv_rmse_mean"], res["before"]["test"]["RMSE"]]
    after = [res["after"]["cv_rmse_mean"], res["after"]["test"]["RMSE"]]
    fig = go.Figure([
        go.Bar(x=cats, y=before, name="Оңтайландыруға дейін", marker=dict(color=t["neutral"], cornerradius=4),
               text=[f"{v:.2f}" for v in before], textposition="outside"),
        go.Bar(x=cats, y=after, name="Оңтайландырудан кейін", marker=dict(color=t["accent"], cornerradius=4),
               text=[f"{v:.2f}" for v in after], textposition="outside"),
    ])
    fig = _base(fig, t, f"{res['model']}: дейін және кейін", 360, "Төмен — жақсы · шкала нөлден басталады")
    fig.update_layout(barmode="group")
    fig.update_yaxes(rangemode="tozero", range=[0, max(before + after) * 1.18])
    return fig
