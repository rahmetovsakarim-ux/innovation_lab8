"""Интерфейс компоненттері: тақырып токендері, карточкалар, баннер, кесте, бос күй."""
from __future__ import annotations

import html
import inspect
import re
from pathlib import Path
from typing import Any

import streamlit as st

from visualization import PLOTLY_CONFIG

CSS_PATH = Path(__file__).parent / "styles.css"

TOKENS = {
    "dark": {
        "bg": "#0A0E1A", "sidebar": "#0D1220", "surface": "#121829", "surface-2": "#0F1524",
        "text": "#E6E9F2", "muted": "#8E97AD", "border": "rgba(148,163,184,0.14)",
        "border-strong": "rgba(148,163,184,0.28)", "hover": "rgba(148,163,184,0.08)",
        "accent": "#3B82F6", "accent-2": "#22D3EE", "violet": "#8B5CF6", "accent-text": "#93C5FD",
        "accent-soft": "rgba(59,130,246,0.13)", "accent-shadow": "rgba(59,130,246,0.25)",
        "good": "#22C55E", "good-soft": "rgba(34,197,94,0.14)", "bad": "#F43F5E", "bad-soft": "rgba(244,63,94,0.14)",
        "warn": "#F59E0B", "warn-soft": "rgba(245,158,11,0.10)",
        "glow-1": "rgba(59,130,246,0.10)", "glow-2": "rgba(139,92,246,0.08)",
        "hero-1": "rgba(59,130,246,0.14)", "hero-2": "rgba(139,92,246,0.08)",
        "shadow": "0 1px 0 rgba(255,255,255,0.03) inset, 0 10px 30px rgba(0,0,0,0.25)",
    },
    "light": {
        "bg": "#F5F7FB", "sidebar": "#FFFFFF", "surface": "#FFFFFF", "surface-2": "#F8FAFD",
        "text": "#1B2233", "muted": "#5B6478", "border": "rgba(15,23,42,0.09)",
        "border-strong": "rgba(15,23,42,0.18)", "hover": "rgba(15,23,42,0.04)",
        "accent": "#2563EB", "accent-2": "#0891B2", "violet": "#7C3AED", "accent-text": "#1D4ED8",
        "accent-soft": "rgba(37,99,235,0.08)", "accent-shadow": "rgba(37,99,235,0.18)",
        "good": "#16A34A", "good-soft": "rgba(22,163,74,0.10)", "bad": "#E11D48", "bad-soft": "rgba(225,29,72,0.08)",
        "warn": "#D97706", "warn-soft": "rgba(217,119,6,0.08)",
        "glow-1": "rgba(37,99,235,0.07)", "glow-2": "rgba(124,58,237,0.05)",
        "hero-1": "rgba(37,99,235,0.08)", "hero-2": "rgba(124,58,237,0.05)",
        "shadow": "0 1px 2px rgba(15,23,42,0.04), 0 8px 24px rgba(15,23,42,0.06)",
    },
}


def inject_css(theme: str) -> None:
    tokens = "".join(f"--{k}:{v};" for k, v in TOKENS[theme].items())
    base = CSS_PATH.read_text(encoding="utf-8") if CSS_PATH.exists() else ""
    st.markdown(f"<style>:root{{{tokens}}}\n{base}</style>", unsafe_allow_html=True)


def esc(s: Any) -> str:
    return html.escape(str(s))


def md_bold(s: str) -> str:
    """**жуан** → <b>жуан</b> (мәтін алдымен escape жасалады)."""
    return re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", esc(s))


def html_block(markup: str) -> None:
    st.markdown(markup, unsafe_allow_html=True)


def page_header(eyebrow: str, title: str, subtitle: str = "") -> None:
    html_block(f"<div class='page-head'><div class='eyebrow'>{esc(eyebrow)}</div>"
               f"<div class='page-title'>{esc(title)}</div>"
               f"<div class='page-sub'>{esc(subtitle)}</div></div>")


def section(title: str, subtitle: str = "") -> None:
    html_block(f"<div class='section-title'>{esc(title)}</div>"
               + (f"<div class='section-sub'>{esc(subtitle)}</div>" if subtitle else ""))


def kpi_card(label: str, value: str, hint: str = "", accent: str = "", delta: tuple[str, str] | None = None,
             small: bool = False) -> None:
    d = f"<div class='kpi-delta {delta[1]}'>{esc(delta[0])}</div>" if delta else ""
    html_block(f"<div class='card kpi-accent {accent}'><div class='kpi-label'>{esc(label)}</div>"
               f"<div class='kpi-value{' sm' if small else ''}'>{esc(value)}</div>"
               f"<div class='kpi-hint'>{esc(hint)}</div>{d}</div>")


def method_card(tag: str, title: str, text: str, tag_cls: str = "") -> None:
    html_block(f"<div class='card method-card'><span class='tag {tag_cls}'>{esc(tag)}</span>"
               f"<h4>{esc(title)}</h4><p>{esc(text)}</p></div>")


def empty_state(icon: str, title: str, text: str) -> None:
    html_block(f"<div class='empty'><div class='icon'>{icon}</div><h3>{esc(title)}</h3><p>{esc(text)}</p></div>")


def callout(text: str, kind: str = "") -> None:
    html_block(f"<div class='callout {kind}'>{md_bold(text)}</div>")


def banner(status: str, meta: list[tuple[str, str]], note: str = "") -> None:
    items = "".join(f"<div>{esc(k)}<b>{esc(v)}</b></div>" for k, v in meta)
    n = f"<div class='note'>{md_bold(note)}</div>" if note else ""
    html_block(f"<div class='banner'><div class='status'><span class='dot'></span>{esc(status)}</div>"
               f"<div class='meta'>{items}</div>{n}</div>")


def ranking_html(df) -> None:
    rows = []
    for _, r in df.iterrows():
        if r["Статус"] == "Қате":
            rows.append(f"<tr><td>—</td><td><b>{esc(r['Модель'])}</b></td><td class='num' colspan='4'>"
                        f"<span class='mono'>{esc(r['error'])[:120]}</span></td>"
                        f"<td><span class='tag bad'>Қате</span></td></tr>")
            continue
        best = r["Статус"] == "Ең жақсы"
        tag = "<span class='tag good'>Ең жақсы</span>" if best else "<span class='tag muted'>Сәтті</span>"
        r2_style = " style='color:var(--bad)'" if r["R²"] < 0 else ""
        rows.append(
            f"<tr class='{'best' if best else ''}'><td><span class='rank-pos'>{int(r['Орын'])}</span></td>"
            f"<td><b>{esc(r['Модель'])}</b></td><td class='num'>{r['RMSE']:.3f}</td>"
            f"<td class='num'>{r['MAE']:.3f}</td><td class='num'{r2_style}>{r['R²']:.4f}</td>"
            f"<td class='num'>{r['Оқыту уақыты, с']:.3f} с</td><td>{tag}</td></tr>")
    html_block("<div class='table-wrap'><table class='rank-table'><thead><tr><th>Орын</th><th>Модель</th>"
               "<th class='num'>RMSE ↓</th><th class='num'>MAE ↓</th><th class='num'>R² ↑</th>"
               "<th class='num'>Оқыту уақыты</th><th>Статус</th></tr></thead><tbody>"
               + "".join(rows) + "</tbody></table></div>")


def insights_block(ins: dict[str, list[str]]) -> None:
    titles = [("summary", "Негізгі қорытынды"), ("metrics", "Метрикалар түсіндірмесі"),
              ("comparison", "Модельдерді салыстыру"), ("residuals", "Қателерді талдау"),
              ("cv", "Кросс-валидация"), ("limits", "Шектеулер"), ("next", "Келесі экспериментке ұсыныстар")]
    body = ""
    for key, title in titles:
        if ins.get(key):
            body += f"<h5>{esc(title)}</h5><ul>" + "".join(f"<li>{md_bold(t)}</li>" for t in ins[key]) + "</ul>"
    html_block("<div class='insights'><div class='head'><div class='spark'>✦</div>"
               "<div><b>AI Experiment Insights</b><div class='kpi-hint'>Нақты есептелген метрикалар негізінде "
               "Python логикасымен жасалған автоматты талдау (сыртқы API қолданылмайды)</div></div></div>"
               f"{body}</div>")


# ---------- Streamlit API нұсқаларымен үйлесімділік ----------
def _supports(fn, param: str) -> bool:
    try:
        return param in inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False


_CHART_WIDTH = {"width": "stretch"} if _supports(st.plotly_chart, "width") else {"use_container_width": True}
_DF_WIDTH = {"width": "stretch"} if _supports(st.dataframe, "width") else {"use_container_width": True}


def chart(fig, key: str | None = None) -> None:
    st.plotly_chart(fig, config=PLOTLY_CONFIG, theme=None, key=key, **_CHART_WIDTH)


def dataframe(df, **kwargs) -> None:
    st.dataframe(df, hide_index=True, **_DF_WIDTH, **kwargs)


def wide(fn) -> dict:
    """Батырманы толық енге созу үшін нұсқаға сай аргумент (st.button, st.download_button, ...)."""
    if _supports(fn, "width"):
        return {"width": "stretch"}
    if _supports(fn, "use_container_width"):
        return {"use_container_width": True}
    return {}
