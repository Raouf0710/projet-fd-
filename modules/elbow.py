"""Choix de k pour K-NN : courbe d'Elbow et courbe d'erreur, en validation croisée.

Seul le jeu d'apprentissage est utilisé : le jeu de test ne sert pas à choisir k.
"""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import Pipeline

from modules import training
from modules.algorithms.base import CLASSIFICATION, encoder

MAX_ROWS = 10_000


def _errors(distances, neighbours, y_reference, y_true, task, weights, n_classes):
    """Erreur pour chaque k = 1..kmax à partir d'une seule recherche de voisins."""
    n, k_max = neighbours.shape
    if weights == "distance":
        with np.errstate(divide="ignore"):
            w = 1.0 / distances
        exact = distances[:, 0] == 0
        w[exact] = (distances[exact] == 0).astype(float)
    else:
        w = np.ones_like(distances)
    labels = y_reference[neighbours]
    errors = np.empty(k_max)
    if task == CLASSIFICATION:
        votes = np.zeros((n, n_classes))
        rows = np.arange(n)
        for k in range(k_max):
            votes[rows, labels[:, k]] += w[:, k]
            errors[k] = np.mean(np.argmax(votes, axis=1) != y_true)
    else:
        predictions = np.cumsum(w * labels, axis=1) / np.cumsum(w, axis=1)
        errors = np.sqrt(np.mean((predictions - y_true[:, None]) ** 2, axis=0))
    return errors


def elbow_point(errors):
    """Coude : point de la courbe (avant le minimum) le plus éloigné de la droite début → minimum."""
    best = int(np.argmin(errors))
    if best < 2:
        return best + 1
    x = np.linspace(0, 1, best + 1)
    segment = errors[:best + 1]
    span = segment[0] - segment[-1]
    if span <= 0:
        return best + 1
    y = (segment - segment[-1]) / span
    distances = 1 - x - y
    # Évalue uniquement les points intérieurs : si aucun ne passe sous la corde, retourne k_min.
    interior_idx = int(np.argmax(distances[1:best])) + 1
    if distances[interior_idx] <= 1e-12:
        return best + 1
    return interior_idx + 1


def k_search(data, config, k_max, weights, metric, scale):
    X, y = data.X_train, data.y_train
    notes = []
    if len(y) > MAX_ROWS:
        n_classes = y.nunique() if config.task == CLASSIFICATION else 0
        can_stratify = (config.task == CLASSIFICATION and config.stratify
                        and y.value_counts().min() >= 2
                        and min(MAX_ROWS, len(y) - MAX_ROWS) >= n_classes)
        if can_stratify:
            X, _, y, _ = train_test_split(X, y, train_size=MAX_ROWS, stratify=y, random_state=config.seed)
        else:
            chosen = np.random.default_rng(config.seed).choice(len(y), MAX_ROWS, replace=False)
            X, y = X.iloc[chosen], y.iloc[chosen]
        notes.append(f"Courbes calculées sur un échantillon de {MAX_ROWS} lignes d'apprentissage.")
    if config.task == CLASSIFICATION:
        classes = list(data.classes)
        target = np.array([classes.index(v) for v in y])
    else:
        classes, target = [], y.to_numpy(dtype=float)
    sample = training.Dataset(X, None, y, None, data.classes, data.steps, [])
    folds = list(training.splitter(sample, config).split(X, y))
    k_max = int(min(k_max, min(len(fit) for fit, _ in folds)))

    validation, learning = [], []
    for fit_index, check_index in folds:
        pipeline = Pipeline(training.preparation_steps(data) + [("encode", encoder(scale))])
        Z_fit = pipeline.fit_transform(X.iloc[fit_index])
        Z_check = pipeline.transform(X.iloc[check_index])
        search = NearestNeighbors(n_neighbors=k_max, metric=metric).fit(Z_fit)
        for Z, index, store in ((Z_check, check_index, validation), (Z_fit, fit_index, learning)):
            distances, neighbours = search.kneighbors(Z)
            store.append(_errors(distances, neighbours, target[fit_index], target[index],
                                 config.task, weights, len(classes)))
    validation, learning = np.array(validation), np.array(learning)
    table = pd.DataFrame({
        "k": np.arange(1, k_max + 1),
        "Erreur de validation": validation.mean(axis=0),
        "Écart-type": validation.std(axis=0),
        "Erreur d'apprentissage": learning.mean(axis=0),
    })
    errors = table["Erreur de validation"].to_numpy()
    k_min = int(np.argmin(errors)) + 1
    k_elbow = elbow_point(errors)
    standard_error = table["Écart-type"].iloc[k_min - 1] / np.sqrt(len(folds))
    # Le coude est retenu s'il est statistiquement aussi bon que le minimum.
    if errors[k_elbow - 1] <= errors[k_min - 1] + standard_error:
        recommended = k_elbow
        reason = ("l'erreur au coude est équivalente au minimum (écart inférieur à une erreur standard) : "
                  "au-delà, le gain n'est pas significatif.")
    else:
        recommended = k_min
        reason = "l'erreur au coude reste nettement supérieure au minimum : le minimum d'erreur est préférable."
    return {"table": table, "k_min": k_min, "k_elbow": k_elbow, "recommended": recommended, "reason": reason,
            "folds": len(folds), "notes": notes,
            "error_name": "Taux d'erreur" if config.task == CLASSIFICATION else "RMSE"}


def comparison_table(search):
    rows = []
    for method, k in (("Coude (Elbow)", search["k_elbow"]), ("Minimum d'erreur", search["k_min"])):
        line = search["table"].iloc[k - 1]
        rows.append({"Méthode": method, "k": k, **line.drop("k").to_dict(),
                     "Recommandé": "✅" if k == search["recommended"] else ""})
    return pd.DataFrame(rows)


def elbow_figure(search):
    table = search["table"]
    figure = go.Figure(go.Scatter(x=table["k"], y=table["Erreur de validation"], mode="lines+markers",
                                  name="Erreur de validation"))
    k = search["k_elbow"]
    figure.add_trace(go.Scatter(x=[k], y=[table["Erreur de validation"].iloc[k - 1]], mode="markers",
                                name=f"Coude : k = {k}", marker={"size": 16, "symbol": "star", "color": "#f59e0b"}))
    figure.add_vline(x=k, line_dash="dot", line_color="#f59e0b")
    figure.update_layout(title="Courbe d'Elbow", xaxis_title="k", yaxis_title=search["error_name"],
                         legend={"orientation": "h", "y": -0.25})
    return figure


def error_figure(search):
    table = search["table"]
    figure = go.Figure()
    figure.add_trace(go.Scatter(x=table["k"], y=table["Erreur d'apprentissage"], mode="lines+markers",
                                name="Apprentissage"))
    figure.add_trace(go.Scatter(x=table["k"], y=table["Erreur de validation"], mode="lines+markers",
                                name="Validation", error_y={"array": table["Écart-type"], "thickness": 1}))
    figure.add_vline(x=search["k_min"], line_dash="dot", line_color="#10b981",
                     annotation_text=f"min : k = {search['k_min']}")
    figure.update_layout(title="Courbe d'erreur", xaxis_title="k", yaxis_title=search["error_name"],
                         legend={"orientation": "h", "y": -0.25})
    return figure
