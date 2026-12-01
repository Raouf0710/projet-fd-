"""Reconnaissance des types de variables et statistiques descriptives."""
import re
import warnings

import numpy as np
import pandas as pd

NUM_CONT = "Numérique continue"
NUM_DISC = "Numérique discrète"
BINARY = "Binaire"
NOMINAL = "Nominale"
ORDINAL = "Ordinale"
DATE = "Date / heure"
TEXT = "Texte libre"
ID = "Identifiant"
MIXED = "Mixte (nombres + texte)"
CONSTANT = "Constante"
EMPTY = "Vide"

KNOWN_ORDERS = [
    ["very low", "low", "medium", "high", "very high"],
    ["très faible", "faible", "moyen", "élevé", "très élevé"],
    ["bas", "moyen", "haut"],
    ["small", "medium", "large"],
    ["petit", "moyen", "grand"],
    ["never", "rarely", "sometimes", "often", "always"],
    ["jamais", "rarement", "parfois", "souvent", "toujours"],
    ["poor", "fair", "good", "very good", "excellent"],
]
DECIMAL_COMMA = re.compile(r"^\s*([+-]?\d+),(\d+)\s*$")
DATE_PATTERN = re.compile(r"^\s*\d{1,4}[-/.]\d{1,2}[-/.]\d{1,4}")


def is_numeric(s):
    return pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_complex_dtype(s)


def to_number(s):
    """Convertit en float ; les valeurs non numériques deviennent manquantes."""
    if is_numeric(s):
        values = s.astype("float64")
    elif pd.api.types.is_datetime64_any_dtype(s):
        return pd.Series(np.nan, index=s.index)
    else:
        text = s.astype(object).map(
            lambda v: DECIMAL_COMMA.sub(r"\1.\2", v) if isinstance(v, str) else v)
        values = pd.to_numeric(text, errors="coerce").astype("float64")
    return values.replace([np.inf, -np.inf], np.nan)


def parse_dates(s):
    if pd.api.types.is_datetime64_any_dtype(s):
        return s
    text = s.astype(object).map(lambda v: str(v) if pd.notna(v) else None)
    first = text.dropna().head(50)
    year_first = first.str.match(r"^\s*\d{4}").mean() > 0.5 if len(first) else True
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            return pd.to_datetime(text, errors="coerce", format="mixed", dayfirst=not year_first)
        except ValueError:
            return pd.to_datetime(text, errors="coerce", format="mixed", dayfirst=not year_first, utc=True)


def known_order(values):
    """Retourne l'ordre naturel des modalités si elles forment une échelle connue."""
    lowered = {str(v).strip().lower(): str(v) for v in values}
    for order in KNOWN_ORDERS:
        if len(lowered) > 1 and set(lowered) <= set(order):
            return [lowered[v] for v in order if v in lowered]
    return None


def column_type(s):
    """Retourne (type détecté, remarque)."""
    values = s.dropna()
    if values.empty:
        return EMPTY, "aucune valeur"
    n, unique = len(values), values.nunique()
    if unique == 1:
        return CONSTANT, "une seule valeur"
    if pd.api.types.is_datetime64_any_dtype(s):
        return DATE, ""
    if unique == 2:
        return BINARY, "2 modalités"
    if is_numeric(s):
        finite = values.replace([np.inf, -np.inf], np.nan).dropna()
        if finite.empty:
            return CONSTANT, "valeurs infinies uniquement"
        integers = bool(np.all(np.mod(finite.to_numpy(dtype="float64"), 1) == 0))
        if integers and finite.nunique() == len(values) and n > 20:
            name = str(s.name)
            named = re.search(r"(?i:(^|[_ ])(id|index)($|[_ ])|^unnamed)|Id$|ID$", name)
            if named or name.lower() in ("id", "index") or bool((finite.diff().dropna() == 1).all()):
                return ID, "valeurs toutes différentes"
        return (NUM_DISC, "entiers") if integers else (NUM_CONT, "")
    ratio = to_number(values).notna().mean()
    if ratio == 1:
        return NUM_CONT, "nombres stockés en texte"
    if ratio >= 0.05:
        return MIXED, f"{ratio:.0%} de valeurs numériques"
    sample = values.head(200).astype(str)
    if sample.str.match(DATE_PATTERN).mean() >= 0.9 and parse_dates(sample).notna().mean() >= 0.9:
        return DATE, "dates stockées en texte"
    if unique <= 10 and known_order(values.unique()):
        return ORDINAL, " < ".join(known_order(values.unique()))
    if n > 20 and unique > 0.5 * n:
        words = sample.str.split().str.len().mean()
        if unique > 0.95 * n and words <= 1.5:
            return ID, "valeurs presque toutes différentes"
        return TEXT, "trop de valeurs différentes"
    return NOMINAL, f"{unique} modalités"


def profile(df):
    rows = []
    for column in df.columns:
        s = df[column]
        kind, note = column_type(s)
        values = s.dropna()
        rows.append({
            "Colonne": column,
            "Type détecté": kind,
            "Type informatique": str(s.dtype),
            "Manquantes": int(s.isna().sum()),
            "% manquantes": round(float(s.isna().mean()) * 100, 2),
            "Uniques": int(values.nunique()),
            "Exemple": str(values.iloc[0])[:60] if len(values) else "",
            "Remarque": note,
        })
    return pd.DataFrame(rows)


def _has_finite(s):
    if isinstance(s.dtype, np.dtype) and np.issubdtype(s.dtype, np.floating):
        return bool(np.isfinite(s.to_numpy(copy=False)).any())
    return bool(s.replace([np.inf, -np.inf], np.nan).notna().any())


def numeric_columns(df):
    return [c for c in df.columns
            if is_numeric(df[c]) and not pd.api.types.is_bool_dtype(df[c]) and _has_finite(df[c])]


def numeric_stats(df):
    rows = []
    for column in numeric_columns(df):
        s = to_number(df[column]).dropna()
        if s.empty:
            continue
        q1, q3 = s.quantile([0.25, 0.75])
        iqr = q3 - q1
        rows.append({
            "Colonne": column, "N": len(s), "Moyenne": s.mean(), "Médiane": s.median(),
            "Écart-type": s.std(), "Min": s.min(), "Q1": q1, "Q3": q3, "Max": s.max(),
            "Asymétrie": s.skew(),
            "Aberrantes (IQR)": int(((s < q1 - 1.5 * iqr) | (s > q3 + 1.5 * iqr)).sum()),
        })
    return pd.DataFrame(rows)


def categorical_stats(df):
    numeric = set(numeric_columns(df))
    rows = []
    for column in df.columns:
        if column in numeric:
            continue
        counts = df[column].value_counts()
        if counts.empty:
            continue
        rows.append({
            "Colonne": column, "N": int(counts.sum()), "Modalités": len(counts),
            "Mode": str(counts.index[0]), "Fréquence du mode": int(counts.iloc[0]),
            "% du mode": round(counts.iloc[0] / counts.sum() * 100, 2),
        })
    return pd.DataFrame(rows)
