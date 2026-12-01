"""Métriques, courbe ROC, matrice de confusion et graphiques de régression."""
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from sklearn.metrics import (accuracy_score, auc, confusion_matrix, f1_score,
                             mean_absolute_error, mean_squared_error, precision_recall_fscore_support,
                             precision_score, r2_score, recall_score, roc_curve)

from modules.algorithms.base import CLASSIFICATION

LOWER_IS_BETTER = {"MAE", "MSE", "RMSE"}


def average_options(classes, positive):
    """Binaire : métriques sur la classe positive ; multi-classes : moyenne pondérée."""
    if len(classes) == 2:
        pos = positive if positive in classes else classes[-1]
        return {"average": "binary", "pos_label": pos}
    return {"average": "weighted"}


def roc_curves(y_true, proba, classes, positive):
    """Courbes ROC : classe positive en binaire, one-vs-rest en multi-classes."""
    pos = positive if positive in classes else classes[-1]
    targets = [pos] if len(classes) == 2 else list(classes)
    y_true = np.asarray(y_true)
    curves = []
    for label in targets:
        truth = y_true == label
        if truth.all() or not truth.any():
            continue  # classe absente du test : courbe non définie
        fpr, tpr, _ = roc_curve(truth, proba[:, list(classes).index(label)])
        curves.append({"classe": label, "fpr": fpr, "tpr": tpr, "auc": auc(fpr, tpr),
                       "support": int(truth.sum())})
    return curves


def metrics(task, y_true, y_pred, proba=None, classes=None, positive=None):
    if task != CLASSIFICATION:
        mse = mean_squared_error(y_true, y_pred)
        return {"MAE": mean_absolute_error(y_true, y_pred), "MSE": mse, "RMSE": float(np.sqrt(mse)),
                "R²": r2_score(y_true, y_pred) if len(y_true) > 1 else np.nan}
    options = dict(average_options(classes, positive), zero_division=0)
    labels = {} if len(classes) == 2 else {"labels": list(classes)}
    result = {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, **options, **labels),
        "Recall": recall_score(y_true, y_pred, **options, **labels),
        "F1-score": f1_score(y_true, y_pred, **options, **labels),
    }
    curves = roc_curves(y_true, proba, classes, positive)
    result["AUC"] = (float(np.average([c["auc"] for c in curves], weights=[c["support"] for c in curves]))
                     if curves else np.nan)
    return result


def report_table(y_true, y_pred, classes):
    labels = list(classes)
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0
    )
    return pd.DataFrame({
        "Classe": [str(c) for c in labels],
        "Precision": precision,
        "Recall": recall,
        "F1-score": f1,
        "Support": support,
    })


def confusion(y_true, y_pred, classes):
    return confusion_matrix(y_true, y_pred, labels=list(classes))


def confusion_figure(matrix, classes, normalize=False, title="Matrice de confusion"):
    values = matrix.astype(float)
    if normalize:
        values = values / np.maximum(values.sum(axis=1, keepdims=True), 1)
    names = [str(c) for c in classes]
    figure = px.imshow(values, x=names, y=names, color_continuous_scale="Blues", aspect="auto",
                       text_auto=(".1%" if normalize else "d") if len(names) <= 20 else False,
                       labels={"x": "Classe prédite", "y": "Classe réelle", "color": ""}, title=title)
    figure.update_xaxes(type="category")
    figure.update_yaxes(type="category")
    return figure


def roc_figure(series, title="Courbe ROC"):
    """series : liste de (nom, fpr, tpr, auc)."""
    figure = go.Figure()
    for name, fpr, tpr, area in series:
        figure.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines", name=f"{name} (AUC = {area:.3f})"))
    figure.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Hasard",
                                line={"dash": "dash", "color": "gray"}))
    figure.update_layout(title=title, xaxis_title="Taux de faux positifs", yaxis_title="Taux de vrais positifs",
                         legend={"orientation": "h", "y": -0.25}, height=500)
    return figure


def _sample(y_true, y_pred, limit=5000):
    frame = pd.DataFrame({"Réel": np.asarray(y_true), "Prédit": np.asarray(y_pred)})
    return frame.sample(limit, random_state=0) if len(frame) > limit else frame


def predicted_figure(y_true, y_pred):
    frame = _sample(y_true, y_pred)
    figure = px.scatter(frame, x="Réel", y="Prédit", title="Valeurs prédites vs réelles", opacity=0.7)
    low, high = frame.min().min(), frame.max().max()
    figure.add_shape(type="line", x0=low, y0=low, x1=high, y1=high, line={"dash": "dash", "color": "gray"})
    return figure


def residual_figures(y_true, y_pred):
    frame = _sample(y_true, y_pred)
    frame["Résidu"] = frame["Réel"] - frame["Prédit"]
    scatter = px.scatter(frame, x="Prédit", y="Résidu", title="Résidus vs prédictions", opacity=0.7)
    scatter.add_hline(y=0, line_dash="dash", line_color="gray")
    histogram = px.histogram(frame, x="Résidu", title="Distribution des résidus", nbins=40)
    return scatter, histogram
