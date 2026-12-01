import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.naive_bayes import GaussianNB, MultinomialNB

from modules.algorithms.base import CLASSIFICATION, Algorithm, encoder
from modules.algorithms.params import Param

AUTO, GAUSSIAN, MULTINOMIAL, MIXED = "Automatique", "Gaussien", "Multinomial", "Catégoriel / mixte"


class NaiveBayesClassifier(ClassifierMixin, BaseEstimator):
    """Naive Bayes : variante gaussienne, multinomiale ou catégorielle/mixte.

    La variante mixte applique la formule du cours : fréquences avec lissage de Laplace
    pour les variables nominales, loi normale pour les variables numériques.
    Une valeur manquante ou inconnue est simplement ignorée dans le produit.
    """

    def __init__(self, variant=AUTO, alpha=1.0, var_smoothing=1e-5):
        self.variant = variant
        self.alpha = alpha
        self.var_smoothing = var_smoothing

    def _choose(self, X):
        numeric = X.select_dtypes(include=np.number)
        if numeric.shape[1] == 0:
            return MIXED
        if numeric.shape[1] < X.shape[1]:
            return MIXED
        values = numeric.to_numpy(dtype=float)
        values = values[~np.isnan(values)]
        if values.size and values.min() >= 0 and np.all(np.mod(values, 1) == 0):
            if float((values == 0).mean()) >= 0.2:
                return MULTINOMIAL
        return GAUSSIAN

    def fit(self, X, y):
        self.variant_ = self._choose(X) if self.variant == AUTO else self.variant
        self.classes_, codes = np.unique(np.asarray(y), return_inverse=True)
        if self.variant_ == MIXED:
            self._fit_mixed(X, codes)
            return self
        self.encoder_ = encoder(scale=False)
        Z = self.encoder_.fit_transform(X)
        if self.variant_ == MULTINOMIAL:
            if Z.min() < 0:
                raise ValueError("MultinomialNB exige des valeurs positives : utilisez la variante "
                                 "gaussienne ou une normalisation Min-Max.")
            self.model_ = MultinomialNB(alpha=self.alpha).fit(Z, y)
        else:
            self.model_ = GaussianNB(var_smoothing=float(self.var_smoothing)).fit(Z, y)
        return self

    def _fit_mixed(self, X, codes):
        k = len(self.classes_)
        self.priors_ = np.bincount(codes, minlength=k) / len(codes)
        self.columns_ = list(X.columns)
        self.tables_ = {}
        numeric = X.select_dtypes(include=np.number)
        max_var = float(np.nan_to_num(numeric.var(ddof=0).max())) if numeric.shape[1] else 1.0
        if max_var <= 0:
            max_var = 1.0
        floor = max(float(self.var_smoothing), 1e-9) * max_var
        for column in self.columns_:
            s = X[column]
            if column in numeric.columns:
                grouped = s.groupby(codes)
                mean = grouped.mean().reindex(range(k)).fillna(s.mean()).fillna(0).to_numpy()
                var = grouped.var(ddof=0).reindex(range(k)).fillna(s.var(ddof=0)).fillna(0).to_numpy()
                self.tables_[column] = ("num", mean, np.maximum(var, floor))
            else:
                categories = pd.Index(s.dropna().unique())
                if len(categories) == 0:
                    continue
                positions = categories.get_indexer(s)
                counts = np.zeros((k, len(categories)))
                np.add.at(counts, (codes[positions >= 0], positions[positions >= 0]), 1)
                total = counts.sum(axis=1, keepdims=True) + self.alpha * len(categories)
                self.tables_[column] = ("cat", categories, (counts + self.alpha) / np.maximum(total, 1e-12))

    def predict_proba(self, X):
        if self.variant_ != MIXED:
            return self.model_.predict_proba(self.encoder_.transform(X))
        with np.errstate(divide="ignore"):
            scores = np.tile(np.log(self.priors_), (len(X), 1))
            for column, table in self.tables_.items():
                if table[0] == "num":
                    _, mean, var = table
                    x = X[column].to_numpy(dtype=float)[:, None]
                    term = -0.5 * (np.log(2 * np.pi * var) + (x - mean) ** 2 / var)
                    scores += np.nan_to_num(term, nan=0.0, neginf=-1e12)
                else:
                    _, categories, probabilities = table
                    positions = categories.get_indexer(X[column])
                    known = positions >= 0
                    scores[known] += np.maximum(np.log(probabilities[:, positions[known]].T), -1e12)
        scores -= scores.max(axis=1, keepdims=True)
        proba = np.exp(scores)
        return proba / proba.sum(axis=1, keepdims=True)

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


class NaiveBayes(Algorithm):
    key, name, order, tasks = "naive_bayes", "Naive Bayes", 2, (CLASSIFICATION,)

    def params(self, task):
        return [
            Param("variant", "Variante", "choice", AUTO, options=[AUTO, GAUSSIAN, MULTINOMIAL, MIXED],
                  help="Automatique : Multinomial sur comptages/données creuses d'entiers ≥ 0 (≥ 20 % de zéros), "
                       "Gaussien sur les autres numériques, Catégoriel/mixte sinon."),
            Param("alpha", "Lissage alpha (Laplace)", "float", 1.0, 0.01, 10.0,
                  help="Utilisé par les variantes multinomiale et catégorielle."),
            Param("var_smoothing", "Lissage variance (Gaussien)", "float", 1e-5, 1e-9, 1.0,
                  help="Part de variance maximale ajoutée pour stabiliser la loi normale (ex. 0.001 sur pixels).",
                  step=1e-5, fmt="%.6f"),
        ]

    def build(self, params, task, seed):
        return [("model", NaiveBayesClassifier(
            params["variant"], float(params["alpha"]), float(params.get("var_smoothing", 1e-5))
        ))]

    def details(self, pipeline, task):
        model = pipeline.named_steps["model"]
        classes = [str(c) for c in model.classes_]
        items = [("text", "Variante utilisée", model.variant_)]
        if model.variant_ == MIXED:
            priors = model.priors_
        elif model.variant_ == GAUSSIAN:
            priors = model.model_.class_prior_
        else:
            priors = np.exp(model.model_.class_log_prior_)
        items.append(("table", "Probabilités a priori P(C)",
                      pd.DataFrame({"Classe": classes, "P(C)": priors})))
        if model.variant_ == MIXED:
            numeric, categorical = [], []
            for column, table in model.tables_.items():
                for i, label in enumerate(classes):
                    if table[0] == "num":
                        numeric.append({"Variable": column, "Classe": label, "Moyenne": table[1][i],
                                        "Variance": table[2][i]})
                    else:
                        for j, category in enumerate(table[1][:30]):
                            categorical.append({"Variable": column, "Modalité": str(category), "Classe": label,
                                                "P(modalité | classe)": table[2][i, j]})
            if categorical:
                items.append(("table", "Probabilités conditionnelles", pd.DataFrame(categorical)))
            if numeric:
                items.append(("table", "Paramètres gaussiens", pd.DataFrame(numeric)))
        else:
            names = [n.split("__", 1)[1] for n in model.encoder_.get_feature_names_out()]
            if model.variant_ == GAUSSIAN:
                values, title = model.model_.theta_, "Moyenne de chaque variable par classe"
            else:
                values, title = np.exp(model.model_.feature_log_prob_), "P(variable | classe)"
            headers = [f"Classe {c}" for c in classes] if "Variable" in classes else classes
            table = pd.DataFrame(values.T, columns=headers)
            table.insert(0, "Variable", names)
            items.append(("table", title, table))
        return items
