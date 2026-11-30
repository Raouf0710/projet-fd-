"""Prédiction d'une nouvelle observation ou par lot avec les valeurs d'origine."""
import numpy as np
import pandas as pd

from modules import data_analysis as da
from modules import preprocessing as pp
from modules.algorithms.base import CLASSIFICATION


def input_schema(df_raw, features, limit=200):
    schema = []
    for column in features:
        s = df_raw[column]
        values = s.dropna()
        if not pd.api.types.is_bool_dtype(s) and not pd.api.types.is_datetime64_any_dtype(s) and len(values):
            numbers = da.to_number(values)
            if da.is_numeric(s) or numbers.notna().mean() >= pp.MIXED_THRESHOLD:
                valid = numbers.dropna()
                if valid.nunique() > 2:
                    is_int = bool(np.all(np.mod(valid.to_numpy(dtype="float64"), 1) == 0))
                    schema.append({
                        "name": column,
                        "kind": "number",
                        "default": float(valid.median()),
                        "is_int": is_int,
                        "help": f"min {valid.min():g} · max {valid.max():g}",
                    })
                    continue
        if 0 < values.nunique() <= limit:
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


def predict_batch(result, df):
    """Prédit sur un DataFrame contenant les variables attendues et ajoute Prédiction / P(classe)."""
    features = list(result["features"])
    missing = [c for c in features if c not in df.columns]
    if missing:
        raise ValueError(
            f"Colonne(s) manquante(s) pour la prédiction : {', '.join(map(str, missing))}."
        )
    if df.empty:
        raise ValueError("Le fichier ne contient aucune ligne à prédire.")
    frame = df[features]
    pipeline = result["pipeline"]
    pred_cols = {"Prédiction": pipeline.predict(frame)}
    if result["task"] == CLASSIFICATION:
        proba = pipeline.predict_proba(frame)
        classes = list(pipeline.classes_)
        indices = {c: i for i, c in enumerate(classes)}
        ordered = [c for c in (result.get("classes") or classes) if c in indices] or classes
        for label in ordered:
            pred_cols[f"P({label})"] = proba[:, indices[label]]
    overlap = [c for c in pred_cols if c in df.columns]
    base = df.drop(columns=overlap) if overlap else df
    return pd.concat([base, pd.DataFrame(pred_cols, index=df.index)], axis=1)
