"""Interface commune à tous les algorithmes."""
from abc import ABC, abstractmethod

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

CLASSIFICATION = "classification"
REGRESSION = "regression"


class Algorithm(ABC):
    key = ""
    name = ""
    order = 100
    tasks = (CLASSIFICATION, REGRESSION)
    needs_k = False  # True : les courbes de choix de k sont exigées avant l'exécution

    def params(self, task):
        return []

    @abstractmethod
    def build(self, params, task, seed):
        """Retourne les étapes finales du pipeline : [(nom, transformateur), ..., (« model », estimateur)]."""

    def details(self, pipeline, task):
        """Éléments propres à l'algorithme : liste de (type, titre, contenu).
        Types : « table », « code », « graph » (DOT), « text », « importance », « figure »."""
        return []


def encoder(scale):
    """Imputation des manquants restants + One-Hot des variables nominales (+ standardisation)."""
    numeric = [("imputer", SimpleImputer(strategy="median", keep_empty_features=True))]
    if scale:
        numeric.append(("scaler", StandardScaler()))
    categorical = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent", keep_empty_features=True)),
        ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist", max_categories=50,
                                 sparse_output=False))])
    return ColumnTransformer([
        ("num", Pipeline(numeric), make_column_selector(dtype_include=np.number)),
        ("cat", categorical, make_column_selector(dtype_exclude=np.number))])


def encoded_names(pipeline):
    return [n.split("__", 1)[1] for n in pipeline.named_steps["encode"].get_feature_names_out()]


def importance_table(names, values):
    table = pd.DataFrame({"Variable": names, "Importance": values})
    return table.sort_values("Importance", ascending=False).reset_index(drop=True)
