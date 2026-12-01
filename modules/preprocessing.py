"""Prétraitement : chaque opération est une « étape » rejouable.

Une étape = {"op": nom, "column": colonne ou None, "params": {...}}.
Les paramètres appris (moyenne, min, max, modalités...) sont séparés de l'application :
au moment de l'entraînement ils sont recalculés sur le jeu d'apprentissage uniquement,
ce qui évite la fuite de données.
"""
import operator

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from modules import data_analysis as da
from modules.algorithms.params import Param

MIXED_THRESHOLD = 0.7  # part de nombres à partir de laquelle une colonne mixte devient numérique


def _op(label, family, params=(), row=False, dataset=False):
    return {"label": label, "family": family, "params": list(params), "row": row, "dataset": dataset}


BINS = Param("bins", "Nombre de classes", "int", 4, 2, 50)

OPERATIONS = {
    "drop_column": _op("Supprimer la colonne", "Suppression"),
    "drop_rows_missing": _op("Supprimer les lignes où la valeur manque", "Suppression", row=True, dataset=True),
    "drop_rows_value": _op("Supprimer les lignes selon une condition", "Suppression", [
        Param("condition", "Condition", "choice", "==", options=["==", "!=", "<", "<=", ">", ">=", "contient"]),
        Param("value", "Valeur", "text", "")], row=True),
    "drop_duplicates": _op("Supprimer les doublons", "Suppression", row=True, dataset=True),
    "drop_outliers_iqr": _op("Supprimer les valeurs aberrantes (IQR)", "Valeurs aberrantes",
                             [Param("factor", "Facteur IQR", "float", 1.5, 0.5, 5.0)], row=True),
    "drop_outliers_zscore": _op("Supprimer les valeurs aberrantes (Z-score)", "Valeurs aberrantes",
                                [Param("threshold", "Seuil |z|", "float", 3.0, 1.0, 6.0)], row=True),
    "cap_outliers_iqr": _op("Écrêter les valeurs aberrantes (IQR)", "Valeurs aberrantes",
                            [Param("factor", "Facteur IQR", "float", 1.5, 0.5, 5.0)]),
    "to_numeric": _op("Convertir en numérique (texte → manquant)", "Nettoyage"),
    "to_text": _op("Convertir en nominale (texte)", "Nettoyage"),
    "clean_text": _op("Nettoyer le texte (espaces, minuscules)", "Nettoyage"),
    "datetime_parts": _op("Décomposer la date (année, mois, jour)", "Nettoyage"),
    "impute_mean": _op("Remplacer les manquants par la moyenne", "Valeurs manquantes"),
    "impute_median": _op("Remplacer les manquants par la médiane", "Valeurs manquantes"),
    "impute_mode": _op("Remplacer les manquants par le mode", "Valeurs manquantes"),
    "impute_constant": _op("Remplacer les manquants par une constante", "Valeurs manquantes",
                           [Param("value", "Valeur", "text", "0")]),
    "minmax": _op("Normalisation Min-Max", "Normalisation", [
        Param("new_min", "Nouveau minimum", "float", 0.0, -1000.0, 1000.0),
        Param("new_max", "Nouveau maximum", "float", 1.0, -1000.0, 1000.0)]),
    "zscore": _op("Normalisation Z-score", "Normalisation"),
    "decimal_scaling": _op("Normalisation par mise à l'échelle décimale", "Normalisation"),
    "robust": _op("Normalisation robuste (médiane / IQR)", "Normalisation"),
    "log1p": _op("Transformation logarithmique log(1+x)", "Transformation"),
    "discretize": _op("Discrétisation", "Transformation", [
        Param("method", "Méthode", "choice", "Amplitudes égales",
              options=["Amplitudes égales", "Effectifs égaux"]), BINS]),
    "smoothing": _op("Lissage par classes (binning)", "Transformation", [
        Param("method", "Lissage par", "choice", "Moyenne", options=["Moyenne", "Médiane", "Frontières"]), BINS]),
    "label_encode": _op("Encodage par étiquettes (Label)", "Codification"),
    "ordinal_encode": _op("Encodage ordinal (ordre choisi)", "Codification",
                          [Param("order", "Ordre croissant, séparé par des virgules", "text", "")]),
    "onehot": _op("Encodage One-Hot (disjonctif)", "Codification"),
    "binary_encode": _op("Encodage binaire", "Codification"),
    "frequency_encode": _op("Encodage par fréquence", "Codification"),
}

# Seules ces opérations sont reprises sur la variable cible lors de la modélisation.
TARGET_OPERATIONS = {"to_numeric", "to_text", "clean_text", "discretize"}


def make_step(op, column=None, **params):
    defaults = {p.name: p.default for p in OPERATIONS[op]["params"]}
    return {"op": op, "column": column, "params": {**defaults, **params}}


def describe(step):
    text = OPERATIONS[step["op"]]["label"]
    if step["params"]:
        text += " (" + ", ".join(f"{k}={v}" for k, v in step["params"].items()) + ")"
    return text


def text_value(v):
    if pd.isna(v):
        return np.nan
    if isinstance(v, (float, np.floating)) and float(v).is_integer():
        return str(int(v))
    return str(v)


def as_text(s):
    return pd.Series([text_value(v) for v in s], index=s.index, dtype=object, name=s.name)


def _numbers(s, strict):
    values = da.to_number(s)
    if strict:
        if da.is_numeric(s) and not pd.api.types.is_bool_dtype(s):
            return values
        if values.notna().sum() == 0:
            raise ValueError(f"La colonne « {s.name} » n'est pas numérique.")
        if values.notna().sum() < s.notna().sum():
            raise ValueError(f"La colonne « {s.name} » contient du texte : appliquez d'abord "
                             "« Convertir en numérique » ou un encodage.")
    return values


def _bounds(values, factor):
    q1, q3 = values.quantile([0.25, 0.75])
    return q1 - factor * (q3 - q1), q3 + factor * (q3 - q1)


def row_mask(df, step):
    """Lignes à conserver pour une opération de suppression."""
    op, column, params = step["op"], step["column"], step["params"]
    if op == "drop_duplicates":
        return ~df.duplicated(subset=[column] if column else None)
    if op == "drop_rows_missing":
        return df[column].notna() if column else df.notna().all(axis=1)
    s = df[column]
    if op == "drop_outliers_iqr":
        values = _numbers(s, True)
        low, high = _bounds(values, params["factor"])
        return ~((values < low) | (values > high))
    if op == "drop_outliers_zscore":
        values = _numbers(s, True)
        std = values.std() or 1.0
        return ~(((values - values.mean()) / std).abs() > params["threshold"])
    condition, value = params["condition"], str(params["value"]).strip()
    if value == "":
        raise ValueError("Indiquez une valeur pour la condition.")
    if condition == "contient":
        return ~(as_text(s).str.contains(value, case=False, regex=False, na=False).astype(bool))
    number = pd.to_numeric(value.replace(",", "."), errors="coerce")
    compare = {"==": operator.eq, "!=": operator.ne, "<": operator.lt,
               "<=": operator.le, ">": operator.gt, ">=": operator.ge}[condition]
    values = da.to_number(s)
    if pd.notna(number) and values.notna().any():
        matched = compare(values, number) & values.notna()
        if condition == "!=":
            matched = matched | (s.notna() & values.isna())
    elif condition in ("==", "!="):
        matched = compare(as_text(s), value) & s.notna()
    else:
        raise ValueError("Les comparaisons < et > exigent une colonne et une valeur numériques.")
    return ~matched.astype(bool)


def _fit_series(s, step):
    """Apprend les paramètres d'une transformation sur une série."""
    op, column, params = step["op"], step["column"], step["params"]
    if op in ("impute_mean", "impute_median"):
        values = _numbers(s, True).dropna()
        if values.empty:
            raise ValueError(f"« {column} » ne contient aucune valeur numérique finie.")
        return {"fill": values.mean() if op == "impute_mean" else values.median(), "numeric": True}
    if op == "impute_mode":
        numeric = da.is_numeric(s) and not pd.api.types.is_bool_dtype(s)
        base = da.to_number(s) if numeric else s
        mode = base.mode(dropna=True)
        if mode.empty:
            raise ValueError(f"« {column} » est entièrement vide : aucun mode.")
        return {"fill": mode.iloc[0], "numeric": numeric}
    if op == "impute_constant":
        value = str(params["value"])
        if da.is_numeric(s) and not pd.api.types.is_bool_dtype(s):
            number = pd.to_numeric(value.replace(",", "."), errors="coerce")
            if pd.isna(number):
                raise ValueError(f"« {column} » est numérique : la constante doit être un nombre.")
            return {"fill": float(number), "numeric": True}
        return {"fill": value, "numeric": False}
    if op in ("minmax", "zscore", "decimal_scaling", "robust", "cap_outliers_iqr", "log1p",
              "discretize", "smoothing"):
        values = _numbers(s, True).dropna()
        if values.empty:
            raise ValueError(f"« {column} » ne contient aucune valeur numérique finie.")
        if op == "minmax":
            if params["new_max"] <= params["new_min"]:
                raise ValueError("Le nouveau maximum doit dépasser le nouveau minimum.")
            return {"min": values.min(), "max": values.max()}
        if op == "zscore":
            std = values.std(ddof=0)
            return {"center": values.mean(), "scale": std if std > 0 else 1.0}
        if op == "robust":
            q1, q3 = values.quantile([0.25, 0.75])
            return {"center": values.median(), "scale": (q3 - q1) or 1.0}
        if op == "decimal_scaling":
            top = float(values.abs().max())
            scale = 1.0
            while top / scale >= 1.0:
                next_scale = scale * 10.0
                if not np.isfinite(next_scale):
                    scale = 1e308
                    break
                scale = next_scale
            return {"center": 0.0, "scale": scale}
        if op == "cap_outliers_iqr":
            low, high = _bounds(values, params["factor"])
            return {"low": low, "high": high}
        if op == "log1p":
            if values.min() < 0:
                raise ValueError("Le logarithme exige des valeurs positives ou nulles.")
            return {}
        bins = int(params["bins"])
        equal_frequency = op == "smoothing" or params["method"] == "Effectifs égaux"
        edges = (np.quantile(values, np.linspace(0, 1, bins + 1)) if equal_frequency
                 else np.linspace(values.min(), values.max(), bins + 1))
        edges = np.unique(edges)
        if len(edges) < 2:
            raise ValueError(f"« {column} » n'a pas assez de valeurs différentes.")
        state = {"edges": edges}
        if op == "smoothing":
            codes = _bin_codes(values.to_numpy(), edges)
            grouped = values.groupby(codes)
            stats = grouped.median() if params["method"] == "Médiane" else grouped.mean()
            state.update(stats=stats.to_dict(), low=grouped.min().to_dict(), high=grouped.max().to_dict(),
                         default=values.median())
        return state
    if op in ("label_encode", "onehot", "binary_encode", "ordinal_encode", "frequency_encode"):
        text = as_text(s).dropna()
        if text.empty:
            raise ValueError(f"« {column} » ne contient aucune modalité non manquante.")
        categories = sorted(text.unique(), key=_natural_key)
        if op == "onehot" and len(categories) > 100:
            raise ValueError(f"{len(categories)} modalités : trop pour un One-Hot (maximum 100). "
                             "Utilisez l'encodage par fréquence ou binaire.")
        if op == "ordinal_encode":
            order = [v.strip() for v in str(params["order"]).split(",") if v.strip()]
            missing = [c for c in categories if c not in order]
            if missing:
                raise ValueError("Modalités absentes de l'ordre indiqué : " + ", ".join(missing[:10]))
            categories = order
        if op == "frequency_encode":
            return {"frequencies": text.value_counts(normalize=True).to_dict()}
        return {"categories": categories}
    return {}


def fit_step(df, step):
    """Apprend les paramètres d'une transformation de colonne."""
    return _fit_series(df[step["column"]], step)


def _natural_key(value):
    try:
        return (0, float(value), value)
    except ValueError:
        return (1, 0.0, value)


def _bin_codes(values, edges):
    return np.clip(np.searchsorted(edges, values, side="right") - 1, 0, len(edges) - 2)


_DATE_PARTS = ("annee", "mois", "jour", "jour_semaine")


def _date_part_names(existing_columns, column, prefix=None):
    """Construit 4 noms de colonnes sans collision pour la décomposition de dates."""
    base = prefix or column
    existing = set(existing_columns) - {column}
    names = []
    for part in _DATE_PARTS:
        candidate = f"{base}_{part}"
        n = 2
        while candidate in existing or candidate in names:
            candidate = f"{base}_{part}_{n}"
            n += 1
        names.append(candidate)
    return tuple(names)


def _unique_date_prefix(existing_columns, column):
    existing = set(existing_columns) - {column}
    prefix, n = f"{column}_dt", 2
    while any(f"{prefix}_{part}" in existing for part in _DATE_PARTS):
        prefix = f"{column}_dt{n}"
        n += 1
    return prefix


def _replace_cols(cols, column, new_columns):
    """Remplace une colonne par une ou plusieurs colonnes dans un dictionnaire ordonné."""
    clash = [c for c in new_columns if c in cols and c != column]
    if clash:
        raise ValueError(f"La colonne « {clash[0]} » existe déjà.")
    rebuilt = {}
    for name, series in cols.items():
        if name == column:
            for new_name, new_series in new_columns.items():
                rebuilt[new_name] = new_series if new_series.name == new_name else new_series.rename(new_name)
        else:
            rebuilt[name] = series
    return rebuilt


def _replace(df, column, new_columns):
    """Remplace une colonne par une ou plusieurs colonnes, à la même position."""
    cols = _replace_cols({c: df[c] for c in df.columns}, column, new_columns)
    return pd.DataFrame(cols, index=df.index)


def _transform_multi(s, step, state, existing_columns):
    op, column, params = step["op"], step["column"], step["params"]
    if op == "datetime_parts":
        dates = da.parse_dates(s)
        names = _date_part_names(existing_columns, column, prefix=params.get("prefix"))
        return {
            names[0]: dates.dt.year.astype("float64"),
            names[1]: dates.dt.month.astype("float64"),
            names[2]: dates.dt.day.astype("float64"),
            names[3]: dates.dt.day_of_week.astype("float64"),
        }
    if op in ("onehot", "binary_encode"):
        categories = state["categories"]
        if not categories:
            return {column: s}
        text = as_text(s)
        if op == "onehot":
            return {f"{column}={c}": (text == c).astype("int8") for c in categories}
        codes = text.map({c: i + 1 for i, c in enumerate(categories)}).fillna(0).astype(int)
        width = len(categories).bit_length()
        return {f"{column}_bit{b}": ((codes // 2 ** b) % 2).astype("int8")
                for b in reversed(range(width))}
    return None


def _transform_single(s, step, state):
    op, params = step["op"], step["params"]
    if op == "to_numeric":
        return da.to_number(s)
    if op == "to_text":
        return as_text(s)
    if op == "clean_text":
        return as_text(s).map(lambda v: " ".join(v.split()).lower() if isinstance(v, str) else v)
    if op.startswith("impute_"):
        if state["numeric"]:
            return da.to_number(s).fillna(float(state["fill"]))
        return s.astype(object).where(s.notna(), state["fill"])
    if op in ("label_encode", "ordinal_encode"):
        return as_text(s).map({c: i for i, c in enumerate(state["categories"])}).astype("float64")
    if op == "frequency_encode":
        text = as_text(s)
        new = text.map(state["frequencies"]).astype("float64")
        return new.mask(text.notna() & new.isna(), 0.0)
    values = da.to_number(s)
    if op == "minmax":
        span = (state["max"] - state["min"]) or 1.0
        return (values - state["min"]) / span * (params["new_max"] - params["new_min"]) + params["new_min"]
    if op in ("zscore", "robust", "decimal_scaling"):
        return (values - state["center"]) / state["scale"]
    if op == "cap_outliers_iqr":
        return values.clip(state["low"], state["high"])
    if op == "log1p":
        return np.log1p(values.where(values >= 0))
    edges = state["edges"]
    codes = pd.Series(_bin_codes(values.fillna(edges[0]).to_numpy(), edges), index=s.index)
    if op == "discretize":
        width = len(str(len(edges) - 1))
        labels = {i: f"C{i + 1:0{width}d} [{edges[i]:.4g} ; {edges[i + 1]:.4g}]"
                  for i in range(len(edges) - 1)}
        new = codes.map(labels).astype(object)
    elif params["method"] == "Frontières":
        low = codes.map(state["low"]).astype("float64").fillna(values)
        high = codes.map(state["high"]).astype("float64").fillna(values)
        new = low.where((values - low) <= (high - values), high)
    else:
        new = codes.map(state["stats"]).astype("float64").fillna(state["default"])
    return new.where(values.notna())


def _apply_cols_step(cols, step, state):
    """Applique une transformation sur un dictionnaire ordonné {nom: Series} sans reconstruire de DataFrame."""
    op, column = step["op"], step["column"]
    if op == "drop_column":
        cols.pop(column)
        return cols
    s = cols[column]
    replaced = _transform_multi(s, step, state, cols)
    if replaced is not None:
        return _replace_cols(cols, column, replaced)
    new = _transform_single(s, step, state)
    cols[column] = new if new.name == column else new.rename(column)
    return cols


def transform_step(df, step, state):
    op, column = step["op"], step["column"]
    if op == "drop_column":
        return df.drop(columns=column)
    s = df[column]
    replaced = _transform_multi(s, step, state, df.columns)
    if replaced is not None:
        return _replace(df, column, replaced)
    result = df.copy(deep=False)
    result[column] = _transform_single(s, step, state)
    return result


def apply_step(df, step):
    """Applique une étape sur le jeu complet et retourne (nouveau df, message)."""
    column = step["column"]
    if column is not None and column not in df.columns:
        raise ValueError(f"La colonne « {column} » n'existe plus.")
    if OPERATIONS[step["op"]]["row"]:
        keep = row_mask(df, step)
        result = df[keep]
        if result.empty:
            raise ValueError("Cette opération supprimerait toutes les lignes.")
        return result, f"{len(df) - len(result)} ligne(s) supprimée(s)"
    if column is None:
        raise ValueError("Choisissez une colonne.")
    before = int(df[column].isna().sum())
    result = transform_step(df, step, fit_step(df, step))
    if result.shape[1] == 0:
        raise ValueError("Impossible de supprimer toutes les colonnes.")
    if column in result.columns:
        after = int(result[column].isna().sum())
        return result, f"manquantes : {before} → {after}"
    return result, f"{result.shape[1]} colonnes au total"


def run_steps(df, steps):
    if not steps:
        return df, []
    cols = {c: df[c] for c in df.columns}
    index = df.index
    work_df = df
    log = []
    for step in steps:
        op, column = step["op"], step["column"]
        if column is not None and column not in cols:
            raise ValueError(f"La colonne « {column} » n'existe plus.")
        if OPERATIONS[op]["row"]:
            if work_df is None:
                work_df = pd.DataFrame(cols, index=index)
            keep = row_mask(work_df, step)
            result = work_df[keep]
            if result.empty:
                raise ValueError("Cette opération supprimerait toutes les lignes.")
            log.append(f"{len(work_df) - len(result)} ligne(s) supprimée(s)")
            work_df = result
            cols = {c: work_df[c] for c in work_df.columns}
            index = work_df.index
            continue
        if column is None:
            raise ValueError("Choisissez une colonne.")
        s = cols[column]
        before = int(s.isna().sum())
        state = _fit_series(s, step)
        cols = _apply_cols_step(cols, step, state)
        if not cols:
            raise ValueError("Impossible de supprimer toutes les colonnes.")
        work_df = None
        if column in cols:
            after = int(cols[column].isna().sum())
            log.append(f"manquantes : {before} → {after}")
        else:
            log.append(f"{len(cols)} colonnes au total")
    return (work_df if work_df is not None else pd.DataFrame(cols, index=index)), log


class RecipeTransformer(TransformerMixin, BaseEstimator):
    """Rejoue les transformations de colonnes à l'intérieur d'un pipeline scikit-learn."""

    def __init__(self, steps=()):
        self.steps = steps

    def fit(self, X, y=None):
        cols = {c: X[c] for c in X.columns}
        last_use = {}
        for idx, step in enumerate(self.steps):
            if step["column"] is not None:
                last_use[step["column"]] = idx
        self.fitted_ = []
        for idx, step in enumerate(self.steps):
            column = step["column"]
            if OPERATIONS[step["op"]]["row"] or column not in cols:
                continue
            try:
                state = _fit_series(cols[column], step)
            except ValueError as err:
                msg = str(err)
                # Laisse passer uniquement les cas limites d'un pli (colonne vide, constante ou modalités absentes).
                if any(k in msg for k in ("valeurs positives", "existe déjà", "doit dépasser")):
                    raise
                continue
            if step["op"] in ("drop_column", "datetime_parts", "onehot", "binary_encode") or last_use[column] > idx:
                cols = _apply_cols_step(cols, step, state)
            self.fitted_.append((step, state))
        if not cols:
            raise ValueError("Toutes les variables explicatives ont été supprimées.")
        return self

    def transform(self, X):
        cols = {c: X[c] for c in X.columns}
        for step, state in self.fitted_:
            if step["column"] in cols:
                cols = _apply_cols_step(cols, step, state)
        return pd.DataFrame(cols, index=X.index)


def auto_steps(df, target=None, normalization="minmax", cap_outliers=False,
               drop_duplicates=True, encode=True, max_missing=0.6):
    """Construit le plan de prétraitement adapté au type de chaque colonne."""
    steps = []
    work = df

    def add_row(op, column=None, **params):
        nonlocal work
        step = make_step(op, column, **params)
        work, _ = apply_step(work, step)
        steps.append(step)

    if drop_duplicates and work.duplicated().any():
        add_row("drop_duplicates")
    if target is not None:
        if da.column_type(work[target])[0] == da.MIXED:
            ratio = da.to_number(work[target].dropna()).notna().mean()
            add_row("to_numeric" if ratio >= MIXED_THRESHOLD else "to_text", target)
        if work[target].isna().any():
            add_row("drop_rows_missing", target)

    cols = {c: work[c] for c in work.columns}

    def add_col(op, column, **params):
        nonlocal cols
        step = make_step(op, column, **params)
        state = _fit_series(cols[column], step)
        cols = _apply_cols_step(cols, step, state)
        if not cols:
            raise ValueError("Impossible de supprimer toutes les colonnes.")
        steps.append(step)

    for column in list(cols):
        if column == target:
            continue
        s = cols[column]
        kind, _ = da.column_type(s)
        if kind in (da.EMPTY, da.CONSTANT, da.ID, da.TEXT) or s.isna().mean() > max_missing:
            add_col("drop_column", column)
            continue
        if kind == da.DATE:
            default_names = tuple(f"{column}_{part}" for part in _DATE_PARTS)
            if any(name in cols and name != column for name in default_names):
                prefix = _unique_date_prefix(cols, column)
                part_names = _date_part_names(cols, column, prefix=prefix)
                add_col("datetime_parts", column, prefix=prefix)
            else:
                part_names = default_names
                add_col("datetime_parts", column)
            for name in part_names:
                part_s = cols[name]
                part_unique = part_s.nunique()
                if part_unique <= 1:
                    add_col("drop_column", name)
                    continue
                if part_s.isna().any():
                    add_col("impute_median", name)
                already_unit = (normalization == "minmax" and part_unique <= 2
                                and set(part_s.dropna().unique()) <= {0, 1})
                if normalization != "none" and not already_unit:
                    add_col(normalization, name)
            continue
        if kind == da.MIXED:
            ratio = da.to_number(s.dropna()).notna().mean()
            add_col("to_numeric" if ratio >= MIXED_THRESHOLD else "to_text", column)
            s = cols[column]
        numeric = da.is_numeric(s) and not pd.api.types.is_bool_dtype(s)
        if not numeric and kind not in (da.NOMINAL, da.ORDINAL):
            if da.to_number(s.dropna()).notna().all():
                add_col("to_numeric", column)
                s = cols[column]
                numeric = True
        unique = da.to_number(s).nunique() if numeric else s.nunique()
        if unique <= 1 or (numeric and da.to_number(s).isna().mean() > max_missing):
            add_col("drop_column", column)
        elif numeric:
            if da.to_number(s).isna().any():
                if unique <= 10:
                    add_col("impute_mode", column)
                elif abs(da.to_number(s).skew()) > 1:
                    add_col("impute_median", column)
                else:
                    add_col("impute_mean", column)
            if unique > 10 and cap_outliers:
                add_col("cap_outliers_iqr", column)
                s = cols[column]
                unique = da.to_number(s).nunique()
            already_unit = (normalization == "minmax" and unique <= 2
                            and set(da.to_number(s).dropna().unique()) <= {0, 1})
            if normalization != "none" and not already_unit:
                add_col(normalization, column)
        else:
            text = as_text(s).dropna()
            if text.str.split().str.join(" ").str.lower().nunique() < text.nunique():
                add_col("clean_text", column)
                s = cols[column]
            if s.isna().any():
                add_col("impute_mode", column)
                s = cols[column]
            if encode:
                values = as_text(s).dropna().unique()
                order = da.known_order(values)
                existing_other = set(cols) - {column}
                onehot_clash = any(f"{column}={v}" in existing_other for v in values)
                if len(values) <= 2:
                    add_col("label_encode", column)
                elif order:
                    add_col("ordinal_encode", column, order=",".join(order))
                elif len(values) <= 15 and not onehot_clash:
                    add_col("onehot", column)
                else:
                    add_col("frequency_encode", column)
    return steps
