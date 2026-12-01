"""Réseau de neurones – Perceptron multi-couches (MLP) pour classification et régression."""
import math

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin
from sklearn.neural_network import MLPClassifier, MLPRegressor

from modules.algorithms.base import (
    CLASSIFICATION,
    REGRESSION,
    Algorithm,
    encoded_names,
    encoder,
    importance_table,
)
from modules.algorithms.params import Param

_ARCHITECTURES = {
    "Très petit (32)": (32,),
    "Petit (64)": (64,),
    "Moyen (128, 64)": (128, 64),
    "Large (256, 128, 64)": (256, 128, 64),
    "Profond (256, 128, 64, 32)": (256, 128, 64, 32),
    "Très large (512, 256, 128)": (512, 256, 128),
}

_ACTIVATIONS = {
    "ReLU": "relu",
    "Tanh": "tanh",
    "Logistique (sigmoïde)": "logistic",
}

_SOLVERS = {
    "Adam": "adam",
    "SGD (descente stochastique)": "sgd",
    "L-BFGS (quasi-Newton)": "lbfgs",
}


class _BaseMLPMixin:
    """Socle commun pour les estimateurs MLP classification et régression."""

    def __init__(
        self,
        hidden_layer_sizes=(128, 64),
        activation="relu",
        solver="adam",
        alpha=0.0001,
        learning_rate_init=0.001,
        max_iter=300,
        early_stopping=True,
        batch_size=256,
        random_state=42,
    ):
        self.hidden_layer_sizes = hidden_layer_sizes
        self.activation = activation
        self.solver = solver
        self.alpha = alpha
        self.learning_rate_init = learning_rate_init
        self.max_iter = max_iter
        self.early_stopping = early_stopping
        self.batch_size = batch_size
        self.random_state = random_state

    def _effective_fit_options(self, n_samples, is_classification, class_counts=None):
        """Désactive l'early stopping si l'échantillon/pli est trop petit et borne batch_size."""
        can_early_stop = False
        if self.solver in ("adam", "sgd") and self.early_stopping:
            n_val = int(math.ceil(0.1 * n_samples))
            n_fit = n_samples - n_val
            if n_val >= 2 and n_fit >= 2:
                if is_classification:
                    n_classes = len(class_counts)
                    can_early_stop = (
                        n_val >= n_classes
                        and n_fit >= n_classes
                        and int(class_counts.min()) >= 2
                    )
                else:
                    can_early_stop = True
        eff_n = (n_samples - int(math.ceil(0.1 * n_samples))) if can_early_stop else n_samples
        eff_batch = max(1, min(int(self.batch_size), max(1, eff_n)))
        return can_early_stop, eff_batch

    def _fit_inner(self, X_arr, y_target, estimator_cls, can_early_stop, eff_batch):
        est = estimator_cls(
            hidden_layer_sizes=self.hidden_layer_sizes,
            activation=self.activation,
            solver=self.solver,
            alpha=float(self.alpha),
            learning_rate_init=float(self.learning_rate_init),
            max_iter=int(self.max_iter),
            early_stopping=can_early_stop,
            batch_size=eff_batch,
            random_state=self.random_state,
            verbose=False,
        )
        est.fit(X_arr, y_target)
        self.estimator_ = est
        self.early_stopping_used_ = can_early_stop
        self.coefs_ = est.coefs_
        self.intercepts_ = est.intercepts_
        self.loss_ = getattr(est, "loss_", None)
        self.best_loss_ = getattr(est, "best_loss_", None)
        self.best_validation_score_ = getattr(est, "best_validation_score_", None)
        self.loss_curve_ = getattr(est, "loss_curve_", None)
        self.validation_scores_ = getattr(est, "validation_scores_", None)
        self.n_iter_ = int(est.n_iter_)
        self.n_features_in_ = int(est.n_features_in_)


class _MLPClassifier(_BaseMLPMixin, ClassifierMixin, BaseEstimator):
    """Enveloppe sûre autour de MLPClassifier (gère les petits plis en early stopping)."""

    def fit(self, X, y):
        X_arr = np.asarray(X, dtype=float)
        y_arr = np.asarray(y)
        _, counts = np.unique(y_arr, return_counts=True)
        can_early, eff_batch = self._effective_fit_options(len(y_arr), True, counts)
        self._fit_inner(X_arr, y_arr, MLPClassifier, can_early, eff_batch)
        self.classes_ = self.estimator_.classes_
        return self

    def predict_proba(self, X):
        return self.estimator_.predict_proba(np.asarray(X, dtype=float))

    def predict(self, X):
        return self.estimator_.predict(np.asarray(X, dtype=float))


class _MLPRegressor(_BaseMLPMixin, RegressorMixin, BaseEstimator):
    """Enveloppe sûre autour de MLPRegressor avec normalisation automatique de la cible y."""

    def fit(self, X, y):
        X_arr = np.asarray(X, dtype=float)
        y_arr = np.asarray(y, dtype=float).ravel()
        self.y_mean_ = float(np.mean(y_arr))
        std = float(np.std(y_arr))
        self.is_constant_target_ = std == 0.0
        self.y_scale_ = std if std > 0.0 else 1.0
        y_scaled = (y_arr - self.y_mean_) / self.y_scale_

        can_early, eff_batch = self._effective_fit_options(len(y_arr), False)
        self._fit_inner(X_arr, y_scaled, MLPRegressor, can_early, eff_batch)
        return self

    def predict(self, X):
        if self.is_constant_target_:
            return np.full(len(X), self.y_mean_, dtype=float)
        return self.estimator_.predict(np.asarray(X, dtype=float)) * self.y_scale_ + self.y_mean_


def _learning_curve_figure(model, task):
    """Courbe Plotly de la perte (et du score de validation si early stopping est actif)."""
    epochs = list(range(1, len(model.loss_curve_) + 1))
    val_scores = getattr(model, "validation_scores_", None)
    has_val = bool(val_scores) and len(val_scores) == len(epochs)

    figure = make_subplots(specs=[[{"secondary_y": has_val}]])
    figure.add_trace(
        go.Scatter(x=epochs, y=model.loss_curve_, mode="lines", name="Perte (entraînement)"),
        secondary_y=False,
    )
    if has_val:
        val_label = "Accuracy (validation)" if task == CLASSIFICATION else "R² (validation)"
        figure.add_trace(
            go.Scatter(
                x=epochs,
                y=val_scores,
                mode="lines",
                name=val_label,
                line={"dash": "dot"},
            ),
            secondary_y=True,
        )
        figure.update_yaxes(title_text=val_label, secondary_y=True)
    figure.update_yaxes(title_text="Perte", secondary_y=False)
    figure.update_layout(
        title="Courbe d'apprentissage (par époque)",
        xaxis_title="Époque",
        legend={"orientation": "h", "y": -0.25},
        height=420,
    )
    return figure


class MLP(Algorithm):
    key = "mlp"
    name = "Réseau de neurones (MLP)"
    order = 7
    tasks = (CLASSIFICATION, REGRESSION)

    def params(self, task):
        return [
            Param(
                "architecture",
                "Architecture (couches cachées)",
                "choice",
                "Moyen (128, 64)",
                options=list(_ARCHITECTURES),
                help="Nombre de neurones par couche cachée. Des architectures plus "
                     "larges capturent des relations plus complexes mais sont plus lentes.",
            ),
            Param(
                "activation",
                "Fonction d'activation",
                "choice",
                "ReLU",
                options=list(_ACTIVATIONS),
                help="Fonction non-linéaire appliquée à chaque neurone.",
            ),
            Param(
                "solver",
                "Optimiseur",
                "choice",
                "Adam",
                options=list(_SOLVERS),
                help="Adam : robuste par défaut ; SGD : contrôle fin (taux d'apprentissage) ; "
                     "L-BFGS : petits jeux de données.",
            ),
            Param(
                "alpha",
                "Régularisation L2 (alpha)",
                "float",
                0.0001,
                0.0,
                10.0,
                help="Pénalité L2 sur les poids. Augmenter pour réduire le sur-apprentissage.",
                step=0.0001,
                fmt="%.5f",
            ),
            Param(
                "learning_rate_init",
                "Taux d'apprentissage initial",
                "float",
                0.001,
                0.00001,
                1.0,
                help="Pas d'apprentissage (Adam, SGD). Ignoré pour L-BFGS.",
                step=0.0005,
                fmt="%.5f",
            ),
            Param(
                "max_iter",
                "Époques maximales",
                "int",
                300,
                50,
                5000,
                help="Nombre maximal de passes sur les données. "
                     "Augmenter si le modèle n'a pas convergé.",
            ),
            Param(
                "early_stopping",
                "Arrêt anticipé (early stopping)",
                "bool",
                True,
                help="Réserve 10 % de l'apprentissage pour valider et stopper si le score "
                     "stagne (désactivé automatiquement si le jeu est trop petit ou avec L-BFGS).",
            ),
            Param(
                "batch_size",
                "Taille du batch",
                "int",
                256,
                16,
                4096,
                help="Nombre d'exemples par mise à jour des poids. "
                     "Ignoré pour L-BFGS (batch complet).",
            ),
            Param(
                "scale",
                "Standardiser les variables numériques",
                "bool",
                True,
                help="Fortement recommandé : les réseaux de neurones convergent bien plus "
                     "vite avec des entrées centrées-réduites.",
            ),
        ]

    def build(self, params, task, seed):
        architecture = _ARCHITECTURES.get(params.get("architecture", "Moyen (128, 64)"), (128, 64))
        activation = _ACTIVATIONS.get(params.get("activation", "ReLU"), "relu")
        solver = _SOLVERS.get(params.get("solver", "Adam"), "adam")
        alpha = float(params.get("alpha", 0.0001))
        lr = float(params.get("learning_rate_init", 0.001))
        max_iter = int(params.get("max_iter", 300))
        early = bool(params.get("early_stopping", True))
        batch = int(params.get("batch_size", 256))
        scale = bool(params.get("scale", True))

        cls = _MLPClassifier if task == CLASSIFICATION else _MLPRegressor
        estimator = cls(
            hidden_layer_sizes=architecture,
            activation=activation,
            solver=solver,
            alpha=alpha,
            learning_rate_init=lr,
            max_iter=max_iter,
            early_stopping=early,
            batch_size=batch,
            random_state=seed,
        )
        return [("encode", encoder(scale)), ("model", estimator)]

    def details(self, pipeline, task):
        model = pipeline.named_steps["model"]
        names = encoded_names(pipeline)
        items = []

        layers = " → ".join(str(s) for s in model.hidden_layer_sizes)
        n_params = sum(w.size for w in model.coefs_) + sum(b.size for b in model.intercepts_)
        converged = "✅ oui" if model.n_iter_ < model.max_iter else "⚠️ non (max_iter atteint)"

        summary_parts = [
            f"Architecture : **{layers}**",
            f"Activation : **{model.activation}**",
            f"Optimiseur : **{model.solver}**",
            f"Époques effectuées : **{model.n_iter_}** / {model.max_iter}",
            f"Convergence : **{converged}**",
            f"Paramètres entraînables : **{n_params:,}**".replace(",", " "),
        ]
        if model.best_validation_score_ is not None:
            metric = "Accuracy" if task == CLASSIFICATION else "R²"
            summary_parts.append(f"Meilleur score validation ({metric}) : **{model.best_validation_score_:.4f}**")
        elif model.best_loss_ is not None:
            summary_parts.append(f"Meilleure perte (entraînement) : **{model.best_loss_:.6f}**")
        if model.loss_ is not None:
            suffix = " (cible normalisée)" if task == REGRESSION else ""
            summary_parts.append(f"Perte finale{suffix} : **{model.loss_:.6f}**")
        if model.early_stopping and model.solver in ("adam", "sgd") and not model.early_stopping_used_:
            summary_parts.append("Arrêt anticipé ignoré (jeu d'apprentissage trop petit pour 10 % de validation)")
        items.append(("text", "Architecture du réseau", " · ".join(summary_parts)))

        if model.loss_curve_:
            items.append(("figure", "Courbe d'apprentissage", _learning_curve_figure(model, task)))

        W1 = model.coefs_[0]
        raw_importance = np.sum(np.abs(W1), axis=1)
        if len(names) == len(raw_importance) and len(names) > 0:
            items.append(("importance", "Importance des variables (|poids| couche 1)",
                          importance_table(names, raw_importance)))

        layer_info = []
        for i, (w, b) in enumerate(zip(model.coefs_, model.intercepts_)):
            layer_info.append({
                "Couche": f"{i + 1} ({w.shape[0]}→{w.shape[1]})",
                "Poids (min)": round(float(w.min()), 4),
                "Poids (max)": round(float(w.max()), 4),
                "Poids (moy)": round(float(w.mean()), 4),
                "Poids (σ)": round(float(w.std()), 4),
                "Biais (moy)": round(float(b.mean()), 4),
            })
        items.append(("table", "Statistiques des poids par couche", pd.DataFrame(layer_info)))

        return items
