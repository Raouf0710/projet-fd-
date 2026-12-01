"""Comparaison des algorithmes déjà exécutés sur la même expérience."""
import numpy as np
import pandas as pd
import plotly.express as px

from modules.evaluation import LOWER_IS_BETTER


def table(results):
    rows = []
    for result in results.values():
        cv = result["cv"].set_index("Métrique")
        main = "F1-score" if "F1-score" in result["metrics"] else "RMSE"
        rows.append({
            "Algorithme": result["name"], **result["metrics"],
            f"CV {main} (moyenne)": cv.loc[main, "Moyenne"],
            f"CV {main} (écart-type)": cv.loc[main, "Écart-type"],
            "Entraînement (s)": result["fit_time"], "Prédiction (s)": result["predict_time"],
        })
    return pd.DataFrame(rows)


def metric_names(results):
    return list(next(iter(results.values()))["metrics"])


def best(comparison, metric):
    """Noms des meilleurs algorithmes (plusieurs en cas d'égalité)."""
    values = comparison[metric]
    if values.isna().all():
        return []
    top = values.min() if metric in LOWER_IS_BETTER else values.max()
    return comparison.loc[np.isclose(values, top, rtol=1e-12, atol=1e-12), "Algorithme"].tolist()


def highlighted(comparison, metrics):
    style = "background-color: rgba(16,185,129,0.35); font-weight: bold"

    def mark(column):
        top = column.min() if column.name in LOWER_IS_BETTER else column.max()
        return [style if np.isclose(v, top, rtol=1e-12, atol=1e-12) else "" for v in column]

    numbers = comparison.columns.drop("Algorithme")
    return comparison.style.apply(mark, subset=metrics).format("{:.4f}", subset=numbers, na_rep="—")


def bar_figures(comparison, metrics):
    """Un graphique groupé pour les scores ; un par métrique d'erreur (échelles différentes)."""
    scores = [m for m in metrics if m not in LOWER_IS_BETTER]
    figures = []
    if scores:
        long = comparison.melt("Algorithme", scores, "Métrique", "Valeur")
        figures.append(px.bar(long, x="Métrique", y="Valeur", color="Algorithme", barmode="group",
                              title="Comparaison des scores", text_auto=".3f"))
    for metric in metrics:
        if metric in LOWER_IS_BETTER:
            figures.append(px.bar(comparison, x="Algorithme", y=metric, color="Algorithme",
                                  title=f"{metric} (plus petit = meilleur)", text_auto=".4g"))
    return figures


def time_figure(comparison):
    long = comparison.melt("Algorithme", ["Entraînement (s)", "Prédiction (s)"], "Phase", "Secondes")
    return px.bar(long, x="Algorithme", y="Secondes", color="Phase", barmode="group", title="Temps d'exécution")


def cv_figure(results, metric):
    rows = []
    for result in results.values():
        line = result["cv"].set_index("Métrique").loc[metric]
        rows.append({"Algorithme": result["name"], metric: line["Moyenne"], "Écart-type": line["Écart-type"]})
    return px.bar(pd.DataFrame(rows), x="Algorithme", y=metric, error_y="Écart-type", color="Algorithme",
                  title=f"Validation croisée : {metric}")
