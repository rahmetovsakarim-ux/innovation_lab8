"""Ensemble AI Lab — Ансамбльдік модельдерді интеллектуалды талдау платформасы.

Іске қосу:  streamlit run app.py
"""
from __future__ import annotations

import pandas as pd
import streamlit as st

st.set_page_config(page_title="Ensemble AI Lab", page_icon="◆", layout="wide",
                   initial_sidebar_state="expanded")

import ui  # noqa: E402
import visualization as viz  # noqa: E402
from data_loader import (FEATURE_DESCRIPTIONS, SCALING_NOTE, TARGET_DESCRIPTION, TARGET_NAME,  # noqa: E402
                         dataset_summary, full_frame, missing_report, split_data)
from evaluation import (has_native_importance, native_importance,  # noqa: E402
                        permutation_feature_importance, ranking_table, residual_stats)
from experiments import experiment_summary, run_cross_validation, run_experiment  # noqa: E402
from history import History, compare_records, config_diff, history_table  # noqa: E402
from insights import generate_insights  # noqa: E402
from models import model_params_summary  # noqa: E402
from optimization import SEARCH_SPACES, n_combinations, run_search  # noqa: E402
from report import (metrics_csv, metrics_png, params_json, plotly_png, predictions_csv,  # noqa: E402
                    report_markdown, report_txt)
from utils import (ALL_MODELS, CORE_MODELS, EXTRA_MODELS, METRIC_DESCRIPTIONS,  # noqa: E402
                   MODEL_DESCRIPTIONS, default_config, fmt, fmt_seconds, to_json, validate_config)

PAGES = {
    "home": ("◆", "Басты бет"),
    "data": ("▤", "Деректерді зерттеу"),
    "train": ("▶", "Модельдерді оқыту"),
    "results": ("★", "Нәтижелер және салыстыру"),
    "lab": ("⚗", "Эксперимент зертханасы"),
    "opt": ("⚙", "Гиперпараметрлерді оңтайландыру"),
    "history": ("↺", "Эксперимент тарихы"),
    "export": ("⇩", "Есепті экспорттау"),
}
MAX_SESSION_EXPERIMENTS = 10


# =====================================================================
# Күй және кэш
# =====================================================================
@st.cache_resource
def get_history() -> History:
    return History()


@st.cache_data(show_spinner=False)
def cached_frame() -> pd.DataFrame:
    return full_frame()


@st.cache_data(show_spinner=False)
def cached_summary() -> dict:
    return dataset_summary()


def init_state() -> None:
    ss = st.session_state
    ss.setdefault("experiments", {})  # id -> толық эксперимент (модельдермен), тек осы сессияда
    ss.setdefault("current_id", None)
    ss.setdefault("opt_results", [])
    ss.setdefault("flash", None)
    ss.setdefault("page", "home")
    if ss.get("_goto"):
        ss.page = ss.pop("_goto")


def goto(page: str) -> None:
    st.session_state["_goto"] = page
    st.rerun()


def current_exp() -> dict | None:
    ss = st.session_state
    return ss.experiments.get(ss.current_id) if ss.current_id else None


def previous_exp(exp: dict) -> dict | None:
    ids = list(st.session_state.experiments)
    i = ids.index(exp["id"]) if exp["id"] in ids else -1
    return st.session_state.experiments[ids[i - 1]] if i > 0 else None


def store_experiment(exp: dict) -> None:
    ss = st.session_state
    ss.experiments[exp["id"]] = exp
    while len(ss.experiments) > MAX_SESSION_EXPERIMENTS:
        ss.experiments.pop(next(iter(ss.experiments)))
    ss.current_id = exp["id"]
    try:
        get_history().add(experiment_summary(exp))
    except OSError as e:
        st.warning(f"Тарихқа жазу мүмкін болмады: {e}")


def exp_label(exp: dict) -> str:
    name = f" · {exp['label']}" if exp.get("label") else ""
    return f"#{exp['id']}{name} · {exp['timestamp'][11:]} · {exp['best_model'] or '—'}"


def run_and_store(cfg: dict, label: str = "") -> dict | None:
    errors = validate_config(cfg)
    if errors:
        for e in errors:
            st.error(e)
        return None
    bar = st.progress(0.0, text="Деректер дайындалуда…")

    def cb(i: int, n: int, name: str) -> None:
        bar.progress(min(i / max(n, 1), 1.0),
                     text=f"Оқытылуда: {name} ({i + 1}/{n})" if name else "Бағалау аяқталды")

    try:
        exp = run_experiment(cfg, progress=cb, label=label)
    except Exception as e:
        bar.empty()
        st.error(f"Экспериментті орындау кезінде қате шықты: {e}")
        return None
    bar.empty()
    failed = [n for n, r in exp["results"].items() if r["status"] != "ok"]
    if not exp["best_model"]:
        st.error("Бірде-бір модель сәтті оқытылмады.")
        return None
    store_experiment(exp)
    msg = (f"Эксперимент #{exp['id']} аяқталды: {len(exp['results']) - len(failed)} модель "
           f"{fmt_seconds(exp['runtime'])} ішінде оқытылды.")
    if failed:
        msg += f" Қатемен аяқталғандар: {', '.join(failed)}."
    st.session_state.flash = msg
    return exp


# =====================================================================
# Sidebar
# =====================================================================
def sidebar() -> str:
    with st.sidebar:
        ui.html_block("<div class='brand'><div class='brand-mark'>EA</div><div>"
                      "<div class='brand-name'>Ensemble AI Lab</div>"
                      "<div class='brand-sub'>Regression analytics</div></div></div>")
        st.radio("Навигация", list(PAGES), key="page", label_visibility="collapsed",
                 format_func=lambda k: f"{PAGES[k][0]}   {PAGES[k][1]}")
        st.divider()
        st.toggle("Қараңғы режим", key="dark_mode")
        exp = current_exp()
        if exp:
            st.caption(f"Ағымдағы эксперимент: **#{exp['id']}**  \n{exp['timestamp']}  \n"
                       f"Ең жақсы: {exp['best_model']}")
        else:
            st.caption("Эксперимент әлі жүргізілмеген.")
        st.caption("Деректер: sklearn `load_diabetes` · барлық есептеу жергілікті орындалады.")
    return st.session_state.page


# =====================================================================
# 1. Басты бет
# =====================================================================
def page_home(T: dict) -> None:
    s = cached_summary()
    ui.html_block(
        "<div class='hero'><span class='tag'>Зертханалық жұмыс · Ансамбльдік регрессия</span>"
        "<h1>Ensemble AI Lab</h1>"
        "<p>Bagging, Gradient Boosting және Stacking ансамбльдік әдістерімен диабет прогрессиясының "
        "сандық көрсеткішін болжау, модельдерді RMSE, MAE және R² бойынша әділ салыстыру, қателерді талдау "
        "және гиперпараметрлерді оңтайландыру платформасы.</p></div>")
    st.write("")
    exp = current_exp()
    c = st.columns(4)
    with c[0]:
        ui.kpi_card("Деректер жиыны", "Diabetes", "sklearn.datasets.load_diabetes", "cyan", small=True)
    with c[1]:
        ui.kpi_card("Жазбалар саны", str(s["n_samples"]), "Пациенттер (жолдар)", "cyan")
    with c[2]:
        ui.kpi_card("Белгілер саны", str(s["n_features"]), "Жас, BMI, қысым, қан көрсеткіштері", "cyan")
    with c[3]:
        if exp:
            ui.kpi_card("Соңғы эксперимент", "Аяқталды", f"#{exp['id']} · {exp['timestamp']}", "good", small=True)
        else:
            ui.kpi_card("Соңғы эксперимент", "Жоқ", "Әлі бірде-бір эксперимент жүргізілмеді", "", small=True)

    ui.section("Соңғы эксперимент нәтижелері")
    if not exp:
        ui.empty_state("◇", "Нәтижелер әзірге жоқ",
                       "Метрикалар тек нақты оқытудан кейін көрсетіледі. Зертханалық жұмыстың бастапқы "
                       "параметрлерімен алғашқы экспериментті бастаңыз.")
        st.write("")
        _, mid, _ = st.columns([1, 1, 1])
        if mid.button("Экспериментті бастау →", type="primary", key="home_start", **ui.wide(st.button)):
            goto("train")
    else:
        best = exp["results"][exp["best_model"]]
        left, right = st.columns([1, 1.25])
        with left:
            a, b = st.columns(2)
            with a:
                ui.kpi_card("Ең жақсы модель", exp["best_model"], "RMSE бойынша 1-орын", "", small=True)
            with b:
                n_ok = sum(r["status"] == "ok" for r in exp["results"].values())
                ui.kpi_card("Оқытылған модельдер", str(n_ok), f"Орындалу уақыты {fmt_seconds(exp['runtime'])}", "")
            st.write("")
            a, b, c2 = st.columns(3)
            with a:
                ui.kpi_card("RMSE", fmt(best["RMSE"]), "төмен — жақсы", "violet", small=True)
            with b:
                ui.kpi_card("MAE", fmt(best["MAE"]), "төмен — жақсы", "violet", small=True)
            with c2:
                ui.kpi_card("R²", fmt(best["R2"], 3), "жоғары — жақсы", "violet", small=True)
            st.write("")
            x, y = st.columns(2)
            if x.button("Толық нәтижелер →", type="primary", key="home_res", **ui.wide(st.button)):
                goto("results")
            if y.button("Жаңа эксперимент", key="home_lab", **ui.wide(st.button)):
                goto("lab")
        with right:
            ui.chart(viz.mini_rmse_chart(exp, T), key="home_mini")

    ui.section("Зерттелетін ансамбльдік әдістер")
    c = st.columns(3)
    with c[0]:
        ui.method_card("Bagging", "Bootstrap Aggregating", MODEL_DESCRIPTIONS["Bagging"])
    with c[1]:
        ui.method_card("Boosting", "Gradient Boosting", MODEL_DESCRIPTIONS["Gradient Boosting"])
    with c[2]:
        ui.method_card("Stacking", "Stacking Regressor", MODEL_DESCRIPTIONS["Stacking"])
    st.write("")
    ui.callout("**Ғылыми ескерту:** бұл регрессия есебі. Мақсатты айнымалы — аурудың бір жылдан кейінгі "
               "прогрессиясының сандық көрсеткіші. Қосымша диабеттің бар-жоғын анықтамайды және медициналық "
               "диагноз қоймайды.")


# =====================================================================
# 2. Деректерді зерттеу
# =====================================================================
def page_data(T: dict) -> None:
    ui.page_header("Exploratory Data Analysis", "Деректерді зерттеу",
                   "load_diabetes деректер жиынының құрылымы, статистикасы, таралуы және корреляциялары. "
                   "Деректер өзгертілмей, бастапқы күйінде көрсетіледі.")
    df = cached_frame()
    s = cached_summary()
    c = st.columns(4)
    with c[0]:
        ui.kpi_card("Көлемі", f"{s['n_samples']} × {s['n_features']}", "жолдар × белгілер", "cyan")
    with c[1]:
        ui.kpi_card("Жетіспейтін мәндер", str(s["missing"]), "Барлық бағандар бойынша", "good")
    with c[2]:
        ui.kpi_card("Мақсат ауқымы", f"{s['target_min']:.0f}–{s['target_max']:.0f}", "Прогрессия көрсеткіші", "violet")
    with c[3]:
        ui.kpi_card("Мақсат орташасы", fmt(s["target_mean"], 1), f"std = {fmt(s['target_std'], 1)}", "violet")
    st.write("")
    tabs = st.tabs(["Шолу", "Статистика", "Таралулар", "Корреляция"])
    with tabs[0]:
        n = st.slider("Көрсетілетін жолдар саны", 5, 50, 10, key="data_rows")
        ui.dataframe(df.head(n).round(4))
        ui.callout(SCALING_NOTE, "info")
        left, right = st.columns(2)
        with left:
            ui.section("Белгілер")
            ui.dataframe(pd.DataFrame({"Белгі": list(FEATURE_DESCRIPTIONS),
                                       "Сипаттама": list(FEATURE_DESCRIPTIONS.values())}))
        with right:
            ui.section("Мақсатты айнымалы — target")
            st.write(TARGET_DESCRIPTION)
    with tabs[1]:
        ui.section("Сипаттамалық статистика")
        desc = df.describe().T.rename(columns={"count": "саны", "mean": "орташа", "std": "std", "min": "мин",
                                               "max": "макс", "50%": "медиана"})
        ui.dataframe(desc.round(4).reset_index().rename(columns={"index": "Баған"}))
        ui.section("Жетіспейтін мәндер")
        ui.dataframe(missing_report(df))
    with tabs[2]:
        left, right = st.columns(2)
        with left:
            feat = st.selectbox("Белгі", list(FEATURE_DESCRIPTIONS), key="data_feat",
                                format_func=lambda f: f"{f} — {FEATURE_DESCRIPTIONS[f]}")
            ui.chart(viz.histogram(df[feat], f"Белгінің таралуы: {feat}", T, "accent2",
                                   f"{feat} (масштабталған мән)"), key="data_hist")
        with right:
            ui.chart(viz.histogram(df[TARGET_NAME], "Мақсатты айнымалының таралуы", T, "violet",
                                   "Прогрессия көрсеткіші"), key="data_target")
    with tabs[3]:
        ui.chart(viz.correlation_heatmap(df, T), key="data_corr")
        ui.chart(viz.target_correlation(df, TARGET_NAME, T), key="data_tcorr")


# =====================================================================
# 3. Модельдерді оқыту (зертханалық жұмыстың бастапқы параметрлері)
# =====================================================================
def page_train(T: dict) -> None:
    ui.page_header("Model training", "Модельдерді оқыту",
                   "Зертханалық тапсырманың бастапқы параметрлері: 80% оқыту / 20% тест, random_state = 42. "
                   "Барлық модель бірдей бөліністе оқытылып, бірдей тест жиынында бағаланады.")
    cfg = default_config()
    ui.section("Міндетті ансамбльдік модельдер")
    c = st.columns(3)
    for col, name in zip(c, CORE_MODELS):
        with col:
            ui.method_card("Негізгі", name, MODEL_DESCRIPTIONS[name])
            st.caption(f"`{model_params_summary(name, cfg)}`")
    ui.section("Қосымша салыстыру модельдері", "Негізгі үш алгоритмді алмастырмайды — тек салыстыру үшін")
    c = st.columns(3)
    for col, name in zip(c, EXTRA_MODELS):
        with col:
            ui.method_card("Қосымша", name, MODEL_DESCRIPTIONS[name], "muted")
            st.caption(f"`{model_params_summary(name, cfg)}`")

    ui.section("Оқытылатын модельдер")
    selected = st.multiselect("Модельдер", ALL_MODELS, default=ALL_MODELS, key="train_models",
                              label_visibility="collapsed")
    ui.callout("Stacking ішіндегі SVR масштабқа сезімтал болғандықтан, ол `StandardScaler → SVR` Pipeline-ына "
               "оралған. Масштабтау тек оқыту деректерінде үйретіледі — тест деректері ағып кетпейді.", "info")
    if st.button("▶  Оқытуды бастау", type="primary", key="train_go", disabled=not selected):
        cfg["models"] = selected
        if run_and_store(cfg, label="Бастапқы параметрлер"):
            goto("results")


# =====================================================================
# 4. Нәтижелер және салыстыру
# =====================================================================
def _kpi_delta(exp: dict, metric: str) -> tuple[str, str] | None:
    prev = previous_exp(exp)
    if not prev:
        return None
    key = "R2" if metric == "R²" else metric
    cur = exp["results"][exp["best_model"]][key]
    old = prev["results"][prev["best_model"]][key]
    d = cur - old
    better = d > 0 if key == "R2" else d < 0
    cls = "flat" if abs(d) < 1e-9 else ("good" if better else "bad")
    same_split = (prev["config"]["test_size"] == exp["config"]["test_size"]
                  and prev["config"]["random_state"] == exp["config"]["random_state"])
    note = "" if same_split else " · бөлініс басқа"
    digits = 4 if key == "R2" else 2
    return f"#{prev['id']}-мен салыстырғанда: {d:+.{digits}f}{note}", cls


def page_results(T: dict) -> None:
    ui.page_header("Results", "Нәтижелер және салыстыру",
                   "Модельдердің сапасы, рейтингі, болжамдары, қателері және автоматты талдауы — бір экранда.")
    ss = st.session_state
    if ss.flash:
        st.success(ss.flash)
        ss.flash = None
    exp = current_exp()
    if not exp:
        ui.empty_state("★", "Әзірге нәтиже жоқ",
                       "Нәтижелер экраны нақты оқытудан кейін толтырылады. Модельдерді оқыту бөліміне өтіңіз.")
        st.write("")
        if st.button("Модельдерді оқыту →", type="primary", key="res_go"):
            goto("train")
        return

    if len(ss.experiments) > 1:
        ids = list(reversed(ss.experiments))
        sel_key = f"res_select_{exp['id']}"  # кілт ағымдағы ID-ге байланған — ескі таңдау жаңасын баспайды

        def _pick() -> None:
            ss.current_id = ss[sel_key]

        st.selectbox("Көрсетілетін эксперимент", ids, index=ids.index(exp["id"]),
                     format_func=lambda i: exp_label(ss.experiments[i]), key=sel_key, on_change=_pick)

    rank = ranking_table(exp["results"])
    ok = rank[rank["status"] == "ok"]
    best_name = exp["best_model"]
    best = exp["results"][best_name]
    ins = generate_insights(exp)
    gap_txt = ""
    if len(ok) > 1:
        gap = (ok.iloc[1]["RMSE"] - best["RMSE"]) / best["RMSE"] * 100
        gap_txt = f" Екінші орындағы {ok.iloc[1]['Модель']} моделінен айырма {gap:.1f}%."
    ui.banner(
        "Эксперимент аяқталды",
        [("Эксперимент", f"#{exp['id']}"), ("Деректер жиыны", "Diabetes"),
         ("Модельдер", f"{len(ok)} / {len(rank)}"), ("Бөлініс", f"{exp['n_train']} / {exp['n_test']}"),
         ("Орындалу уақыты", fmt_seconds(exp["runtime"])), ("Ең төмен RMSE", best_name)],
        f"**{best_name}** тест жиынында ең төмен RMSE = {fmt(best['RMSE'])} көрсетті (R² = {fmt(best['R2'], 3)})."
        + gap_txt,
    )

    c = st.columns(4)
    with c[0]:
        ui.kpi_card("Ең жақсы модель", best_name, f"RMSE бойынша 1-орын / {len(ok)}", "", small=True)
    with c[1]:
        ui.kpi_card("RMSE", fmt(best["RMSE"]), "Орташа квадраттық қатенің түбірі · төмен — жақсы", "violet",
                    _kpi_delta(exp, "RMSE"))
    with c[2]:
        ui.kpi_card("MAE", fmt(best["MAE"]), "Орташа абсолюттік қате · төмен — жақсы", "cyan",
                    _kpi_delta(exp, "MAE"))
    with c[3]:
        ui.kpi_card("R²", fmt(best["R2"], 3), "Түсіндірілген дисперсия үлесі · жоғары — жақсы", "good",
                    _kpi_delta(exp, "R²"))

    ui.section("Модельдердің рейтингі", "RMSE бойынша өсу ретімен. MAE мен R² қосымша түсіндіру үшін.")
    ui.ranking_html(rank)

    st.write("")
    ok_models = list(ok["Модель"])
    tabs = st.tabs(["Метрикалар", "Нақты vs болжам", "Қателер", "Белгілер маңыздылығы", "Кросс-валидация"])
    with tabs[0]:
        ui.chart(viz.metric_bar(exp, "RMSE", T), key=f"rmse_{exp['id']}")
        a, b = st.columns(2)
        with a:
            ui.chart(viz.metric_bar(exp, "MAE", T), key=f"mae_{exp['id']}")
        with b:
            ui.chart(viz.metric_bar(exp, "R²", T), key=f"r2_{exp['id']}")
        with st.expander("Метрикалар нені білдіреді?"):
            for k, v in METRIC_DESCRIPTIONS.items():
                st.markdown(f"**{k}** — {v}")
    with tabs[1]:
        m = st.selectbox("Модель", ok_models, key=f"avp_{exp['id']}")
        ui.chart(viz.actual_vs_predicted(exp, m, T), key=f"avp_chart_{exp['id']}_{m}")
        st.caption("Диагональдан жоғары нүктелер — модель асырып болжаған, төмен нүктелер — кемітіп болжаған.")
    with tabs[2]:
        m = st.selectbox("Модель", ok_models, key=f"res_m_{exp['id']}")
        a, b = st.columns(2)
        with a:
            ui.chart(viz.residual_histogram(exp, m, T), key=f"rh_{exp['id']}_{m}")
        with b:
            ui.chart(viz.residual_vs_predicted(exp, m, T), key=f"rp_{exp['id']}_{m}")
        rs = residual_stats(exp["y_test"], exp["results"][m]["predictions"])
        c = st.columns(4)
        with c[0]:
            ui.kpi_card("Орташа қалдық", f"{rs['mean']:+.2f}", f"медиана {rs['median']:+.2f}", small=True)
        with c[1]:
            ui.kpi_card("Асимметрия", f"{rs['skew']:.2f}", "|мән| < 0.5 — шамамен симметриялы", small=True)
        with c[2]:
            ui.kpi_card("±RMSE ішінде", f"{rs['share_within_1rmse'] * 100:.0f}%", "болжамдар үлесі", small=True)
        with c[3]:
            ui.kpi_card("Үлкен қателер", str(rs["n_large"]), "|қалдық| > 2σ", small=True)
        st.caption("Графиктерді визуалды бағалау абсолютті дәлел емес — тест жиыны шағын.")
    with tabs[3]:
        _importance_tab(exp, ok_models, T)
    with tabs[4]:
        _cv_tab(exp, ok_models, T)

    st.write("")
    ui.insights_block(ins)


def _importance_tab(exp: dict, ok_models: list[str], T: dict) -> None:
    a, b = st.columns([1, 2])
    m = a.selectbox("Модель", ok_models, key=f"imp_m_{exp['id']}")
    model = exp["_models"][m]
    methods = (["Ағаш негізіндегі (impurity)"] if has_native_importance(model) else []) + \
              ["Permutation importance"]
    method = b.radio("Әдіс", methods, horizontal=True, key=f"imp_meth_{exp['id']}_{m}")
    key = f"{m}|{method}"
    if key not in exp["importance"]:
        with st.spinner("Маңыздылық есептелуде…"):
            names = list(FEATURE_DESCRIPTIONS)
            if method.startswith("Ағаш"):
                exp["importance"][key] = native_importance(model, names)
            else:
                sp = split_data(exp["config"]["test_size"], exp["config"]["random_state"])
                exp["importance"][key] = permutation_feature_importance(model, sp.X_test, sp.y_test,
                                                                        random_state=exp["config"]["random_state"])
    imp = exp["importance"][key]
    xlabel = "Impurity азаюының үлесі" if method.startswith("Ағаш") else "RMSE өсуі (орт. ± std, 10 қайталау)"
    ui.chart(viz.importance_chart(imp, f"Белгілердің маңыздылығы — {m}", T, FEATURE_DESCRIPTIONS, xlabel),
             key=f"imp_{exp['id']}_{key}")
    ui.callout("**Әдістемелік айырма.** Ағаш негізіндегі маңыздылық оқыту кезінде белгі бойынша бөліністер "
               "қаншалықты қатені азайтқанын көрсетеді (оқыту деректеріне негізделген, мәндері көп белгілерге "
               "бейім). Permutation importance тест жиынында белгіні кездейсоқ араластырғанда RMSE қаншаға "
               "нашарлайтынын өлшейді — кез келген модельге қолданылады. Корреляцияланған белгілер маңыздылықты "
               "бөлісуі мүмкін. Екеуі де **себеп-салдар дәлелі емес**.", "info")


def _cv_tab(exp: dict, ok_models: list[str], T: dict) -> None:
    cv = exp.get("cv")
    a, b = st.columns([1, 3])
    folds = a.select_slider("Fold саны", [3, 5, 10], value=cv["n_splits"] if cv else 5, key=f"cv_k_{exp['id']}")
    b.write("")
    run = b.button("Кросс-валидацияны қайта іске қосу" if cv else "▶  Кросс-валидацияны іске қосу",
                   type="secondary" if cv else "primary", key=f"cv_go_{exp['id']}")
    if run:
        bar = st.progress(0.0, text="Кросс-валидация…")

        def cb(i, n, name):
            bar.progress(min(i / max(n, 1), 1.0), text=f"{name} ({i + 1}/{n})" if name else "Аяқталды")

        try:
            exp["cv"] = run_cross_validation(exp["config"], ok_models, folds, cb)
            get_history().add(experiment_summary(exp))
        except Exception as e:
            st.error(f"Кросс-валидация қатемен аяқталды: {e}")
        bar.empty()
        st.rerun()
    if not exp.get("cv"):
        ui.empty_state("↻", "Кросс-валидация әлі орындалмады",
                       "K-fold кросс-валидация тек оқыту жиынында жүргізіледі және модельдердің fold-тар бойынша "
                       "тұрақтылығын көрсетеді. Тест жиыны қатыспайды.")
        return
    cv = exp["cv"]
    ui.chart(viz.cv_boxplot(cv, T), key=f"cv_{exp['id']}_{cv['n_splits']}")
    rows = [{"Модель": n, "CV RMSE орт.": s["mean"], "std": s["std"],
             "Тест RMSE": exp["results"][n]["RMSE"], "Fold мәндері": ", ".join(f"{v:.1f}" for v in s["folds"])}
            for n, s in sorted(cv["scores"].items(), key=lambda kv: kv[1]["mean"])]
    ui.dataframe(pd.DataFrame(rows).round(3))
    st.caption(f"Есептеу уақыты: {fmt_seconds(cv['time'])}. CV және тест RMSE әртүрлі деректерде есептеледі.")


# =====================================================================
# 5. Эксперимент зертханасы
# =====================================================================
LAB_DEFAULTS = {
    "lab_test_size": 0.2, "lab_rs": 42, "lab_models": list(ALL_MODELS), "lab_label": "",
    "lab_b_n": 10, "lab_b_d": 5, "lab_g_n": 100, "lab_g_lr": 0.1, "lab_g_d": 3,
    "lab_s_d": 4, "lab_s_c": 1.0, "lab_t_d": 5, "lab_f_n": 200, "lab_f_d": 0, "lab_f_l": 1,
}


def _reset_lab() -> None:
    for k, v in LAB_DEFAULTS.items():
        st.session_state[k] = v


def page_lab(T: dict) -> None:
    ui.page_header("Experiment lab", "Эксперимент зертханасы",
                   "Бөлініс пен модельдер параметрлерін өзгертіп, жаңа эксперимент жүргізіңіз. Әр эксперимент "
                   "жеке ID-мен сақталады, нәтижелер алдыңғы эксперименттермен араласпайды.")
    for k, v in LAB_DEFAULTS.items():
        st.session_state.setdefault(k, v)
    st.button("↺  Зертханалық жұмыстың бастапқы параметрлеріне қайтару", on_click=_reset_lab, key="lab_reset")
    with st.form("lab_form"):
        ui.section("Деректерді бөлу және модельдер")
        a, b, c = st.columns([1, 1, 2])
        a.slider("Тест үлесі", 0.10, 0.50, step=0.05, key="lab_test_size",
                 help="Деректердің тест үшін бөлінетін үлесі. Бастапқы мәні 0.20 (80/20).")
        b.number_input("Random state", 0, 100000, step=1, key="lab_rs")
        c.text_input("Эксперимент атауы (міндетті емес)", max_chars=60, key="lab_label")
        st.multiselect("Модельдер", ALL_MODELS, key="lab_models")

        ui.section("Модель параметрлері")
        c1, c2, c3 = st.columns(3)
        with c1:
            st.markdown("**Bagging**")
            st.slider("Ағаштар саны", 1, 300, key="lab_b_n")
            st.slider("Ағаш тереңдігі", 1, 20, key="lab_b_d")
            st.markdown("**Decision Tree**")
            st.slider("Тереңдік", 1, 20, key="lab_t_d")
        with c2:
            st.markdown("**Gradient Boosting**")
            st.slider("Итерациялар (n_estimators)", 10, 1000, step=10, key="lab_g_n")
            st.select_slider("Learning rate", [0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0], key="lab_g_lr")
            st.slider("Ағаш тереңдігі ", 1, 10, key="lab_g_d")
        with c3:
            st.markdown("**Stacking**")
            st.slider("DecisionTree тереңдігі", 1, 20, key="lab_s_d")
            st.select_slider("SVR C", [0.1, 0.5, 1.0, 5.0, 10.0, 50.0, 100.0, 500.0], key="lab_s_c")
            st.markdown("**Random Forest**")
            st.slider("Ағаштар саны ", 10, 500, step=10, key="lab_f_n")
            st.slider("Макс. тереңдік (0 = шектеусіз)", 0, 30, key="lab_f_d")
            st.slider("Жапырақтағы мин. үлгі", 1, 20, key="lab_f_l")
        submitted = st.form_submit_button("▶  Экспериментті іске қосу", type="primary")

    if submitted:
        ss = st.session_state
        cfg = {
            "test_size": round(float(ss.lab_test_size), 2), "random_state": int(ss.lab_rs),
            "models": [m for m in ALL_MODELS if m in ss.lab_models],
            "bagging": {"n_estimators": int(ss.lab_b_n), "max_depth": int(ss.lab_b_d)},
            "boosting": {"n_estimators": int(ss.lab_g_n), "learning_rate": float(ss.lab_g_lr),
                         "max_depth": int(ss.lab_g_d)},
            "stacking": {"dt_max_depth": int(ss.lab_s_d), "svr_c": float(ss.lab_s_c)},
            "tree": {"max_depth": int(ss.lab_t_d)},
            "forest": {"n_estimators": int(ss.lab_f_n), "max_depth": int(ss.lab_f_d),
                       "min_samples_leaf": int(ss.lab_f_l)},
        }
        if run_and_store(cfg, label=ss.lab_label.strip()):
            goto("results")

    prev = current_exp()
    if prev:
        with st.expander(f"Ағымдағы эксперимент #{prev['id']} конфигурациясы"):
            st.code(to_json(prev["config"]), language="json")


# =====================================================================
# 6. Гиперпараметрлерді оңтайландыру
# =====================================================================
def page_opt(T: dict) -> None:
    ui.page_header("Hyperparameter search", "Гиперпараметрлерді оңтайландыру",
                   "GridSearchCV / RandomizedSearchCV тек оқыту жиынында кросс-валидациямен жүреді. Тест жиыны "
                   "іздеу аяқталғаннан кейін соңғы бағалау үшін бір рет қана қолданылады.")
    exp = current_exp()
    base = exp["config"] if exp else default_config()
    st.caption(f"Базалық конфигурация: {'эксперимент #' + exp['id'] if exp else 'бастапқы параметрлер'} "
               f"(test_size={base['test_size']}, random_state={base['random_state']})")
    a, b, c, d = st.columns([1.3, 1.4, 1, 1])
    model = a.selectbox("Модель", list(SEARCH_SPACES), key="opt_model")
    method = b.radio("Әдіс", ["GridSearchCV", "RandomizedSearchCV"], horizontal=True, key="opt_method")
    folds = c.select_slider("Fold саны", [3, 5, 10], value=5, key="opt_cv")
    total = n_combinations(model)
    n_iter = d.slider("Итерациялар", 2, total, min(20, total), key=f"opt_iter_{model}",
                      disabled=method == "GridSearchCV")
    cand = total if method == "GridSearchCV" else n_iter
    with st.expander("Іздеу кеңістігі", expanded=False):
        ui.dataframe(pd.DataFrame([{"Параметр": k, "Мәндер": ", ".join(map(str, v))}
                                   for k, v in SEARCH_SPACES[model].items()]))
    st.caption(f"Үміткерлер: {cand} · барлығы {cand * folds} оқыту (+ соңғы қайта оқыту)."
               + (" Stacking ішкі 5-fold CV қолданатындықтан, ұзағырақ орындалады." if model == "Stacking" else ""))
    if st.button("▶  Оңтайландыруды бастау", type="primary", key="opt_go"):
        with st.spinner(f"{model} үшін {method} орындалуда…"):
            try:
                res = run_search(base, model, "grid" if method == "GridSearchCV" else "random", n_iter, folds)
                res["base_id"] = exp["id"] if exp else None
                st.session_state.opt_results.append(res)
                st.success(f"Оңтайландыру {fmt_seconds(res['total_time'])} ішінде аяқталды.")
            except Exception as e:
                st.error(f"Оңтайландыру кезінде қате: {e}")

    results = st.session_state.opt_results
    if not results:
        ui.empty_state("⚙", "Оңтайландыру әлі жүргізілмеді",
                       "Модельді таңдап, іздеуді іске қосыңыз. Бұл есептеу тек батырманы басқанда орындалады.")
        return
    idx = len(results) - 1
    if len(results) > 1:
        idx = st.selectbox("Нәтиже", list(range(len(results)))[::-1],
                           format_func=lambda i: f"{i + 1}. {results[i]['model']} · {results[i]['method']}",
                           key="opt_pick")
    r = results[idx]
    bt, at = r["before"]["test"], r["after"]["test"]
    d_rmse = at["RMSE"] - bt["RMSE"]
    c = st.columns(4)
    with c[0]:
        ui.kpi_card("CV RMSE: дейін → кейін", f"{fmt(r['before']['cv_rmse_mean'])} → {fmt(r['after']['cv_rmse_mean'])}",
                    "Іріктеу критерийі (оқыту жиыны)", "violet", small=True)
    with c[1]:
        ui.kpi_card("Тест RMSE: дейін → кейін", f"{fmt(bt['RMSE'])} → {fmt(at['RMSE'])}",
                    "Соңғы бағалау", "cyan", (f"{d_rmse:+.2f}", "good" if d_rmse < 0 else "bad"), small=True)
    with c[2]:
        ui.kpi_card("Тест R²: дейін → кейін", f"{fmt(bt['R2'], 3)} → {fmt(at['R2'], 3)}", "", "good", small=True)
    with c[3]:
        ui.kpi_card("Есептеу уақыты", fmt_seconds(r["search_time"]), f"{r['n_candidates']} үміткер × {r['cv']} fold",
                    "", small=True)
    left, right = st.columns([1, 1.3])
    with left:
        ui.section("Ең жақсы параметрлер")
        st.code(to_json(r["best_params"]), language="json")
        if d_rmse >= 0:
            ui.callout("CV бойынша жақсарған параметрлер тест жиынында жақсарту бермеді. Бұл шағын деректерде "
                       "қалыпты құбылыс — тест RMSE бағасының өзі шулы. Таңдау CV негізінде жасалады.")
    with right:
        ui.chart(viz.optimization_compare(r, T), key=f"opt_chart_{idx}")
    ui.section("Үміткерлер рейтингі (CV бойынша, алғашқы 15)")
    ui.dataframe(r["table"].head(15).round(4))
    a, b = st.columns(2)
    a.download_button("⇩ Барлық үміткерлер (CSV)", r["table"].to_csv(index=False).encode("utf-8-sig"),
                      f"optimization_{r['model'].replace(' ', '_')}.csv", "text/csv", key=f"opt_csv_{idx}",
                      **ui.wide(st.download_button))
    payload = {k: v for k, v in r.items() if k != "table"}
    b.download_button("⇩ Нәтиже (JSON)", to_json(payload).encode("utf-8"),
                      f"optimization_{r['model'].replace(' ', '_')}.json", "application/json",
                      key=f"opt_json_{idx}", **ui.wide(st.download_button))


# =====================================================================
# 7. Эксперимент тарихы
# =====================================================================
def page_history(T: dict) -> None:
    ui.page_header("History", "Эксперимент тарихы",
                   "Әр эксперименттің уақыты, конфигурациясы, метрикалары және орындалу уақыты "
                   "data/history.json файлында сақталады (соңғы 50 жазба).")
    h = get_history()
    records = h.load()
    if not records:
        ui.empty_state("↺", "Тарих бос", "Эксперимент жүргізілгеннен кейін ол осында автоматты түрде пайда болады.")
        return
    table = history_table(records)
    ui.dataframe(table.round(4))
    st.download_button("⇩ Тарихты CSV ретінде жүктеу", table.to_csv(index=False).encode("utf-8-sig"),
                       "experiment_history.csv", "text/csv", key="hist_csv")
    if len(records) > 1:
        ui.chart(viz.history_trend(table, T), key="hist_trend")
        ui.section("Екі экспериментті салыстыру")
        ids = [r["id"] for r in reversed(records)]
        by_id = {r["id"]: r for r in records}
        fmt_r = lambda i: f"#{i} · {by_id[i]['timestamp']} · {by_id[i].get('label') or by_id[i]['best_model']}"  # noqa: E731
        a, b = st.columns(2)
        ia = a.selectbox("Эксперимент A", ids, index=1, format_func=fmt_r, key="hist_a")
        ib = b.selectbox("Эксперимент B", ids, index=0, format_func=fmt_r, key="hist_b")
        if ia == ib:
            st.info("Салыстыру үшін екі түрлі эксперимент таңдаңыз.")
        else:
            ra, rb = by_id[ia], by_id[ib]
            cmp = compare_records(ra, rb)
            if cmp.empty:
                st.info("Бұл эксперименттерде ортақ сәтті модельдер жоқ.")
            else:
                ui.chart(viz.compare_bar(cmp, T), key=f"hist_cmp_{ia}_{ib}")
                ui.dataframe(cmp.round(4))
                st.caption("Δ = B − A. RMSE мен MAE үшін теріс Δ — жақсару, R² үшін оң Δ — жақсару.")
            diffs = config_diff(ra, rb)
            ui.section("Конфигурация айырмашылықтары")
            if diffs:
                ui.dataframe(pd.DataFrame(diffs, columns=["Параметр", "A", "B"]).astype(str))
                if any(k in ("test_size", "random_state") for k, _, _ in diffs):
                    ui.callout("Бөлініс параметрлері әртүрлі — эксперименттер әртүрлі тест жиындарында бағаланған, "
                               "сондықтан метрикаларды тікелей салыстыру шартты.")
            else:
                st.caption("Конфигурациялар бірдей.")
    with st.expander("Тарихты тазалау"):
        confirm = st.checkbox("Барлық жазбаны өшіруді растаймын", key="hist_confirm")
        if st.button("Тарихты тазалау", disabled=not confirm, key="hist_clear"):
            h.clear()
            st.rerun()


# =====================================================================
# 8. Есепті экспорттау
# =====================================================================
def page_export(T: dict) -> None:
    ui.page_header("Export", "Есепті экспорттау",
                   "Экспорттағы барлық мән экрандағы эксперимент нәтижелерімен бірдей — сол объектіден алынады.")
    ss = st.session_state
    if not ss.experiments:
        ui.empty_state("⇩", "Экспорттайтын нәтиже жоқ",
                       "Алдымен эксперимент жүргізіңіз. Болжамдар тек осы сессиядағы эксперименттер үшін қолжетімді; "
                       "тарихтағы жинақы метрикаларды «Эксперимент тарихы» бөлімінен CSV ретінде жүктеуге болады.")
        return
    ids = list(reversed(ss.experiments))
    cur = ss.current_id if ss.current_id in ids else ids[0]
    eid = st.selectbox("Эксперимент", ids, index=ids.index(cur), format_func=lambda i: exp_label(ss.experiments[i]),
                       key="exp_pick")
    exp = ss.experiments[eid]
    base = f"ensemble_lab_{exp['id']}"
    dl = ui.wide(st.download_button)

    ui.section("Деректер мен параметрлер")
    c = st.columns(3)
    c[0].download_button("⇩ Метрикалар кестесі (CSV)", metrics_csv(exp), f"{base}_metrics.csv", "text/csv",
                         key="e_m", **dl)
    c[1].download_button("⇩ Нақты және болжанған мәндер (CSV)", predictions_csv(exp), f"{base}_predictions.csv",
                         "text/csv", key="e_p", **dl)
    c[2].download_button("⇩ Эксперимент параметрлері (JSON)", params_json(exp), f"{base}_params.json",
                         "application/json", key="e_j", **dl)

    ui.section("Есеп")
    md = report_markdown(exp)
    c = st.columns(2)
    c[0].download_button("⇩ Қорытынды есеп (Markdown)", md.encode("utf-8"), f"{base}_report.md", "text/markdown",
                         key="e_md", **dl)
    c[1].download_button("⇩ Қорытынды есеп (TXT)", report_txt(exp).encode("utf-8"), f"{base}_report.txt",
                         "text/plain", key="e_txt", **dl)
    with st.expander("Есепті алдын ала қарау"):
        st.markdown(md)

    ui.section("Графиктер (PNG)", "Әр интерактивті графиктің оң жақ жоғарғы панеліндегі 📷 батырмасы да PNG сақтайды.")
    c = st.columns(3)
    bg = c[0].radio("PNG фоны", ["Ашық", "Қараңғы"], horizontal=True, key="e_bg")
    c[1].download_button("⇩ Метрикалар графигі (PNG)", metrics_png(exp, dark=bg == "Қараңғы"),
                         f"{base}_metrics.png", "image/png", key="e_png", **dl)
    if c[2].button("Actual vs Predicted PNG дайындау (Kaleido)", key="e_kal", **ui.wide(st.button)):
        with st.spinner("Kaleido арқылы рендерленуде…"):
            png = plotly_png(viz.actual_vs_predicted(exp, exp["best_model"], viz.THEMES["light"]))
        if png:
            st.download_button("⇩ Actual vs Predicted (PNG)", png, f"{base}_actual_vs_pred.png", "image/png",
                               key="e_kal_dl")
        else:
            st.info("Kaleido немесе ол қажет ететін Chrome табылмады. Графикті «Нәтижелер» бөліміндегі 📷 "
                    "батырмасы арқылы сақтаңыз, не `pip install kaleido` орнатып, `plotly_get_chrome` іске қосыңыз.")


# =====================================================================
# Main
# =====================================================================
def main() -> None:
    init_state()
    st.session_state.setdefault("dark_mode", True)
    theme = "dark" if st.session_state.dark_mode else "light"
    ui.inject_css(theme)
    T = viz.THEMES[theme]
    page = sidebar()
    {"home": page_home, "data": page_data, "train": page_train, "results": page_results, "lab": page_lab,
     "opt": page_opt, "history": page_history, "export": page_export}[page](T)


main()
