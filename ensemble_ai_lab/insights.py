"""AI Experiment Insights — нақты метрикаларға негізделген қазақша автоматты талдау (сыртқы API-сіз)."""
from __future__ import annotations

from typing import Any

import numpy as np

from evaluation import ranking_table, residual_stats
from utils import fmt


def _r2_phrase(r2: float) -> str:
    if r2 < 0:
        return ("теріс, яғни модель тест жиынында мақсатты айнымалының жай орташа мәнін болжаудан да нашар "
                "нәтиже берді")
    if r2 < 0.3:
        return "төмен — модель дисперсияның аз бөлігін ғана түсіндіреді"
    if r2 < 0.6:
        return ("орташа деңгейде. Бұл деректер жиыны үшін әдеттегі нәтиже: 10 белгі аурудың дамуын толық "
                "сипаттауға жеткіліксіз")
    return "жоғары — модель дисперсияның едәуір бөлігін түсіндіреді"


def generate_insights(exp: dict[str, Any]) -> dict[str, list[str]]:
    """Бөлімдерге бөлінген қорытынды: summary, metrics, comparison, residuals, cv, limits, next."""
    rank = ranking_table(exp["results"])
    ok = rank[rank["status"] == "ok"].reset_index(drop=True)
    out: dict[str, list[str]] = {k: [] for k in
                                 ("summary", "metrics", "comparison", "residuals", "cv", "limits", "next")}
    if ok.empty:
        out["summary"].append("Бірде-бір модель сәтті оқытылмады — қорытынды жасау мүмкін емес.")
        return out

    y_test = np.asarray(exp["y_test"], dtype=float)
    best = ok.iloc[0]
    b_name, b_rmse, b_mae, b_r2 = best["Модель"], best["RMSE"], best["MAE"], best["R²"]
    y_std = float(np.std(y_test, ddof=1))

    out["summary"].append(
        f"RMSE бойынша ең төмен қате **{b_name}** моделінде байқалды (RMSE = {fmt(b_rmse)}). "
        f"Бұл модель осы тест жиынында ({exp['n_test']} жазба) салыстырылған {len(ok)} модель арасында "
        f"орташа квадраттық қатенің түбірі бойынша ең жақсы нәтиже көрсетті. Басқа метрикалар мен "
        f"кросс-валидация нәтижелерін де ескеру қажет."
    )

    out["metrics"].append(
        f"MAE = {fmt(b_mae)}: {b_name} болжамы нақты прогрессия мәнінен орта есеппен шамамен "
        f"{fmt(b_mae, 1)} бірлікке ауытқиды. Салыстыру үшін тест жиынындағы мақсатты айнымалының "
        f"стандартты ауытқуы {fmt(y_std, 1)}, ал мәндер ауқымы {fmt(y_test.min(), 0)}–{fmt(y_test.max(), 0)}."
    )
    out["metrics"].append(
        f"R² = {fmt(b_r2, 3)} — модель тест жиынындағы дисперсияның шамамен {b_r2 * 100:.1f}%-ын түсіндіреді. "
        f"Бұл көрсеткіш {_r2_phrase(b_r2)}."
    )
    if b_rmse > 0:
        ratio = b_rmse / b_mae if b_mae else float("nan")
        out["metrics"].append(
            f"RMSE/MAE қатынасы {ratio:.2f}. Қатынас 1-ден неғұрлым үлкен болса, қателер ішінде "
            f"салыстырмалы түрде үлкен ауытқулар соғұрлым көп."
        )

    # Модельдер арасындағы айырмашылық
    if len(ok) > 1:
        second = ok.iloc[1]
        gap = second["RMSE"] - b_rmse
        gap_pct = gap / b_rmse * 100
        worst = ok.iloc[-1]
        out["comparison"].append(
            f"Екінші орындағы {second['Модель']} моделінен айырма — {fmt(gap)} RMSE бірлігі ({gap_pct:.1f}%). "
            f"RMSE ауқымы барлық модель бойынша {fmt(b_rmse)}–{fmt(worst['RMSE'])}."
        )
        if gap_pct < 2:
            out["comparison"].append(
                "Айырма өте аз. Бір ғана train/test бөлінісі мен шағын тест жиыны негізінде бұл "
                "модельдердің біреуін сенімді түрде «жақсырақ» деп айтуға болмайды."
            )
        best_mae = ok.loc[ok["MAE"].idxmin(), "Модель"]
        best_r2 = ok.loc[ok["R²"].idxmax(), "Модель"]
        if best_mae != b_name:
            out["comparison"].append(
                f"MAE бойынша ең жақсы модель басқа — {best_mae} (MAE = {fmt(ok['MAE'].min())}). "
                f"Демек {b_name} үлкен қателерді азырақ жібереді, ал {best_mae} типтік ауытқуы кішірек."
            )
        else:
            out["comparison"].append(f"MAE бойынша да {b_name} бірінші орында — метрикалар келісімді.")
        if best_r2 != b_name:
            out["comparison"].append(f"R² бойынша ең жоғары мән {best_r2} моделінде.")
        if "Decision Tree" in ok["Модель"].values and b_name != "Decision Tree":
            dt = ok[ok["Модель"] == "Decision Tree"].iloc[0]
            impr = (dt["RMSE"] - b_rmse) / dt["RMSE"] * 100
            out["comparison"].append(
                f"Жалғыз Decision Tree моделімен салыстырғанда (RMSE = {fmt(dt['RMSE'])}) {b_name} "
                f"RMSE-ні {impr:.1f}%-ға төмендетті — ансамбльдеу бұл бөліністе пайдасын көрсетті."
            )
    else:
        out["comparison"].append("Тек бір модель оқытылды — салыстыру үшін бірнеше модель таңдаңыз.")

    # Қалдықтар
    rs = residual_stats(y_test, exp["results"][b_name]["predictions"])
    sym = ("шамамен симметриялы" if abs(rs["skew"]) < 0.5
           else ("оңға қарай ығысқан (ұзын оң «құйрық»)" if rs["skew"] > 0 else "солға қарай ығысқан"))
    bias = ("жүйелі ығысу байқалмайды" if abs(rs["mean"]) < 0.1 * rs["std"]
            else ("модель орта есеппен " + ("кемітіп" if rs["mean"] > 0 else "асырып") + " болжауға бейім"))
    out["residuals"].append(
        f"{b_name} қалдықтарының орташасы {fmt(rs['mean'])} (медиана {fmt(rs['median'])}), "
        f"стандартты ауытқуы {fmt(rs['std'])} — {bias}. Таралу {sym} (асимметрия = {rs['skew']:.2f})."
    )
    out["residuals"].append(
        f"Болжамдардың {rs['share_within_1rmse'] * 100:.0f}%-ы ±RMSE шегінде. |қалдық| > 2σ болатын "
        f"үлкен қателер саны: {rs['n_large']} ({rs['share_large'] * 100:.1f}%). "
        f"Ең үлкен ауытқулар: {fmt(rs['min'], 1)} және +{fmt(rs['max'], 1)}."
    )
    if abs(rs["corr_pred_resid"]) > 0.3:
        out["residuals"].append(
            f"Қалдық пен болжам арасында байқалатын байланыс бар (Spearman ρ = {rs['corr_pred_resid']:.2f}). "
            "Бұл модель мақсатты айнымалының кейбір аймақтарында жүйелі қателесетінін меңзейді, бірақ "
            "бұл визуалды/статистикалық белгі ғана, қатаң дәлел емес."
        )
    else:
        out["residuals"].append(
            f"Қалдық пен болжам арасында айқын монотонды байланыс байқалмады (Spearman ρ = "
            f"{rs['corr_pred_resid']:.2f}). Дегенмен шағын тест жиынында бұл абсолютті дәлел емес — "
            "Residual Analysis графигін көзбен де тексеріңіз."
        )

    # Кросс-валидация
    cv = exp.get("cv")
    if cv:
        sc = cv["scores"]
        cv_best = min(sc, key=lambda n: sc[n]["mean"])
        out["cv"].append(
            f"{cv['n_splits']}-fold кросс-валидация (тек оқыту жиынында) бойынша ең төмен орташа RMSE — "
            f"{cv_best}: {fmt(sc[cv_best]['mean'])} ± {fmt(sc[cv_best]['std'])}."
        )
        if cv_best != b_name and b_name in sc:
            out["cv"].append(
                f"Назар аударыңыз: тест жиынындағы жеңімпаз ({b_name}) мен CV жеңімпазы ({cv_best}) сәйкес "
                f"келмейді. {b_name} үшін CV RMSE = {fmt(sc[b_name]['mean'])} ± {fmt(sc[b_name]['std'])}. "
                "Модельдер арасындағы айырма бөліністің кездейсоқтығымен салыстыруға келетін деңгейде."
            )
        elif cv_best == b_name:
            out["cv"].append("CV рейтингі тест нәтижесімен келіседі — бұл қорытындыны нығайтады.")
        stable = min(sc, key=lambda n: sc[n]["std"])
        out["cv"].append(f"Fold-тар арасындағы ең тұрақты модель (ең кіші std): {stable}.")
    else:
        out["cv"].append("Кросс-валидация әлі орындалмады. Нәтиженің тұрақтылығын тексеру үшін оны іске қосыңыз.")

    out["limits"] += [
        f"Деректер жиыны шағын: оқыту {exp['n_train']}, тест {exp['n_test']} жазба. Бір бөлініс нәтижесі "
        "random_state мәніне сезімтал.",
        "Бұл регрессия есебі: модель аурудың бір жылдан кейінгі прогрессиясының сандық көрсеткішін болжайды. "
        "Ол диабеттің бар-жоғын анықтамайды және медициналық диагноз үшін қолданылмайды.",
        "Белгілердің маңыздылығы корреляциялық/модельдік көрсеткіш; ол себеп-салдар байланысын дәлелдемейді.",
    ]
    out["next"] += [
        "Әртүрлі random_state мәндерімен бірнеше эксперимент жүргізіп, рейтингтің тұрақтылығын тексеріңіз.",
        "«Гиперпараметрлерді оңтайландыру» бөлімінде GridSearchCV арқылы Gradient Boosting пен Random Forest "
        "параметрлерін іздеңіз.",
    ]
    if not cv:
        out["next"].insert(0, "Кросс-валидацияны іске қосып, модельдердің fold бойынша өзгергіштігін салыстырыңыз.")
    if "Stacking" in ok["Модель"].values:
        out["next"].append("Stacking үшін SVR C параметрін (мысалы 10–100) арттырып көріңіз: C=1 кезінде SVR "
                           "мақсатты айнымалының масштабына қатысты әлсіз реттелген.")
    return out


def insights_markdown(exp: dict[str, Any]) -> str:
    ins = generate_insights(exp)
    titles = {"summary": "Негізгі қорытынды", "metrics": "Метрикалар түсіндірмесі",
              "comparison": "Модельдерді салыстыру", "residuals": "Қателерді талдау",
              "cv": "Кросс-валидация", "limits": "Шектеулер", "next": "Келесі қадамдар"}
    lines = []
    for key, title in titles.items():
        if ins[key]:
            lines.append(f"### {title}")
            lines += [f"- {t}" for t in ins[key]]
            lines.append("")
    return "\n".join(lines)
