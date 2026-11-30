"""Prédiction d'une nouvelle observation saisie avec les valeurs d'origine."""
import numpy as np
import pandas as pd

from modules import data_analysis as da
from modules.algorithms.base import CLASSIFICATION


def input_schema(df_raw, features, limit=200):
    schema = []
    for column in features:
        s = df_raw[column]
        values = s.dropna()
        if da.is_numeric(s) and not pd.api.types.is_bool_dtype(s) and values.nunique() > 2:
            schema.append({"name": column, "kind": "number", "default": float(values.median()),
                           "help": f"min {values.min():g} · max {values.max():g}"})
        elif 0 < values.nunique() <= limit:
            options = list(values.unique())
            try:
                options = sorted(options)
            except TypeError:
                options = sorted(options, key=str)
            schema.append({"name": column, "kind": "choice", "options": options,
                           "default": values.mode().iloc[0], "help": None})
        else:
            schema.append({"name": column, "kind": "text",
                           "default": str(values.iloc[0]) if len(values) else "", "help": None})
    return schema


def predict(result, values):
    """values : {colonne: valeur ou None}. Retourne (prédiction, probabilités ou None)."""
    row = {}
    for column in result["features"]:
        value = values.get(column)
        row[column] = [np.nan if value is None or value == "" else value]
    frame = pd.DataFrame(row)
    pipeline = result["pipeline"]
    prediction = pipeline.predict(frame)[0]
    probabilities = None
    if result["task"] == CLASSIFICATION:
        probabilities = pd.DataFrame({"Classe": [str(c) for c in pipeline.classes_],
                                      "Probabilité": pipeline.predict_proba(frame)[0]})
    return prediction, probabilities
