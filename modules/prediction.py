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
        if da.is_numeric(s) and not pd.api.types.is_bool_dtype(s):
            values = values.replace([np.inf, -np.inf], np.nan).dropna()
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


def _predict_classification(pipeline, frame, classes):
    ordered = list(classes) if classes else list(pipeline.classes_)
    raw = pipeline.predict_proba(frame)
    index = {label: i for i, label in enumerate(pipeline.classes_)}
    proba = np.zeros((len(frame), len(ordered)))
    for j, label in enumerate(ordered):
        if label in index:
            proba[:, j] = raw[:, index[label]]
    preds = np.asarray([ordered[i] for i in np.argmax(proba, axis=1)], dtype=object)
    return ordered, preds, proba


def predict(result, values):
    """values : {colonne: valeur ou None}. Retourne (prédiction, probabilités ou None)."""
    row = {}
    for column in result["features"]:
        value = values.get(column)
        missing = pd.isna(value) or (isinstance(value, str) and value == "")
        row[column] = [np.nan if missing else value]
    frame = pd.DataFrame(row)
    pipeline = result["pipeline"]
    if result["task"] == CLASSIFICATION:
        ordered, preds, proba = _predict_classification(pipeline, frame, result.get("classes"))
        probabilities = pd.DataFrame({"Classe": [str(c) for c in ordered], "Probabilité": proba[0]})
        return preds[0], probabilities
    return pipeline.predict(frame)[0], None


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
    if result["task"] == CLASSIFICATION:
        ordered, preds, proba = _predict_classification(pipeline, frame, result.get("classes"))
        pred_cols = {"Prédiction": preds}
        for j, label in enumerate(ordered):
            pred_cols[f"P({label})"] = proba[:, j]
    else:
        pred_cols = {"Prédiction": pipeline.predict(frame)}
    overlap = [c for c in pred_cols if c in df.columns]
    base = df.drop(columns=overlap) if overlap else df
    return pd.concat([base, pd.DataFrame(pred_cols, index=df.index)], axis=1)
