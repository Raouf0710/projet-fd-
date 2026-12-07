"""Préparation de X / y, découpage, pipeline et entraînement d'un algorithme."""
import json
import time
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.model_selection import KFold, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline

from modules import data_analysis as da
from modules import evaluation
from modules import preprocessing as pp
from modules.algorithms.base import CLASSIFICATION, REGRESSION


@dataclass
class Config:
    target: str
    features: list
    task: str
    test_size: float = 0.2
    seed: int = 20
    stratify: bool = True
    folds: int = 5
    max_rows: int = 50_000
    positive: str = None

    def signature(self, version):
        """Identifie une expérience : seuls des résultats de même signature sont comparables."""
        content = asdict(self)
        content["features"] = sorted(content["features"])
        return json.dumps([version, content], sort_keys=True)


class Sanitizer(TransformerMixin, BaseEstimator):
    """Garantit des colonnes numériques (float) ou nominales (texte), quel que soit le jeu de données."""

    def fit(self, X, y=None):
        self.columns_, self.numeric_, self.dates_ = list(X.columns), set(), set()
        for column in self.columns_:
            s = X[column]
            if pd.api.types.is_datetime64_any_dtype(s):
                self.numeric_.add(column)
                self.dates_.add(column)
            elif da.is_numeric(s):
                self.numeric_.add(column)
            else:
                values = s.dropna()
                if len(values) and da.to_number(values).notna().mean() >= pp.MIXED_THRESHOLD:
                    self.numeric_.add(column)
        return self

    def transform(self, X):
        # Chemin rapide si toutes les colonnes attendues sont déjà numériques (sans dates).
        if not self.dates_ and len(self.numeric_) == len(self.columns_) and set(self.columns_).issubset(X.columns):
            frame = X if list(X.columns) == self.columns_ else X[self.columns_]
            dtypes = frame.dtypes
            if all(isinstance(dt, np.dtype) and (np.issubdtype(dt, np.floating) or np.issubdtype(dt, np.integer))
                   for dt in dtypes):
                has_inf = any(
                    np.isinf(frame[c].to_numpy(copy=False)).any()
                    for c, dt in zip(self.columns_, dtypes)
                    if np.issubdtype(dt, np.floating)
                )
                if not has_inf:
                    return frame.astype("float64")

        output = {}
        for column in self.columns_:
            s = X[column] if column in X.columns else pd.Series(np.nan, index=X.index)
            if column not in self.numeric_:
                output[column] = pp.as_text(s)
            elif column in self.dates_:
                dates = da.parse_dates(s)  # exprimées en jours depuis le 01/01/1970
                output[column] = (dates - pd.Timestamp("1970-01-01", tz=dates.dt.tz)).dt.total_seconds() / 86400
            elif isinstance(s.dtype, np.dtype) and np.issubdtype(s.dtype, np.floating) and not np.isinf(s.to_numpy(copy=False)).any():
                output[column] = s.astype("float64")
            elif isinstance(s.dtype, np.dtype) and np.issubdtype(s.dtype, np.integer):
                output[column] = s.astype("float64")
            else:
                output[column] = da.to_number(s)
        return pd.DataFrame(output, index=X.index)


@dataclass
class Dataset:
    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series
    classes: list
    steps: list
    warnings: list
    positive: str = None


def default_task(s):
    values = s.dropna()
    numbers = da.to_number(values)
    if len(values) and numbers.notna().mean() >= 0.95:
        unique = numbers.nunique()
        integers = bool(np.all(np.mod(numbers.dropna(), 1) == 0))
        if unique > 20 or (not integers and unique > 10):
            return REGRESSION
    return CLASSIFICATION


def target_values(df_raw, df_prepared, steps, target):
    """Cible : seules les conversions de type et la discrétisation sont reprises."""
    frame = df_raw.loc[df_prepared.index, [target]]
    for step in steps:
        if step["column"] == target and step["op"] in pp.TARGET_OPERATIONS:
            frame = pp.transform_step(frame, step, pp.fit_step(frame, step))
    return frame[target]


def class_labels(y):
    return sorted(y.unique(), key=pp._natural_key)


def prepare(df_raw, df_prepared, steps, config):
    """Construit les jeux d'apprentissage et de test à partir des données brutes (lignes nettoyées)."""
    if not config.features:
        raise ValueError("Sélectionnez au moins une variable explicative.")
    notes = []
    y = target_values(df_raw, df_prepared, steps, config.target)
    if config.task == REGRESSION:
        numbers = da.to_number(y)
        if numbers.notna().sum() < 0.95 * y.notna().sum():
            raise ValueError("La régression exige une cible numérique : choisissez la classification.")
        y = numbers
    else:
        y = pp.as_text(y)
    keep = y.notna()
    if (~keep).any():
        notes.append(f"{(~keep).sum()} ligne(s) sans valeur cible ignorée(s).")
    y = y[keep]
    if len(y) < 10:
        raise ValueError("Il faut au moins 10 lignes avec une cible renseignée.")
    if config.task == CLASSIFICATION:
        count = y.nunique()
        if count < 2:
            raise ValueError("La cible ne contient qu'une seule classe.")
        if count > 100:
            raise ValueError(f"La cible a {count} classes : choisissez la régression ou une autre cible.")

    X = df_raw.loc[y.index, config.features]
    if config.max_rows and len(y) > config.max_rows:
        stratify = y if config.task == CLASSIFICATION and y.value_counts().min() >= 2 else None
        X, _, y, _ = train_test_split(X, y, train_size=config.max_rows, random_state=config.seed,
                                      stratify=stratify)
        notes.append(f"Échantillon aléatoire de {config.max_rows} lignes utilisé.")

    stratify = None
    if config.task == CLASSIFICATION and config.stratify:
        classes_count = y.nunique()
        n_test = int(np.ceil(len(y) * config.test_size))
        if y.value_counts().min() >= 2 and min(n_test, len(y) - n_test) >= classes_count:
            stratify = y
        else:
            notes.append("Stratification impossible (classes trop rares) : découpage aléatoire.")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=config.test_size, random_state=config.seed, stratify=stratify)

    classes, positive = None, config.positive
    if config.task == CLASSIFICATION:
        classes = class_labels(y_train)
        if len(classes) < 2:
            raise ValueError("L'apprentissage ne contient qu'une classe : réduisez la taille du test.")
        unseen = ~y_test.isin(classes)
        if unseen.any():
            X_test, y_test = X_test[~unseen], y_test[~unseen]
            notes.append(f"{unseen.sum()} ligne(s) de test d'une classe absente de l'apprentissage retirée(s).")
        if positive not in classes and len(classes) == 2:
            positive = classes[-1]

    column_steps = [s for s in steps
                    if not pp.OPERATIONS[s["op"]]["row"] and s["column"] != config.target]
    return Dataset(X_train, X_test, y_train, y_test, classes, column_steps, notes, positive=positive)


def preparation_steps(data):
    return [("recipe", pp.RecipeTransformer(data.steps)), ("sanitize", Sanitizer())]


def splitter(data, config):
    folds = min(config.folds, len(data.y_train))
    if config.task == CLASSIFICATION:
        smallest = int(data.y_train.value_counts().min())
        if smallest >= 2:
            return StratifiedKFold(min(folds, smallest), shuffle=True, random_state=config.seed)
        msg = "Validation croisée non stratifiée : au moins une classe ne compte qu'un exemple d'apprentissage."
        if msg not in data.warnings:
            data.warnings.append(msg)
    return KFold(folds, shuffle=True, random_state=config.seed)


def _align_proba(pipeline, X, classes):
    """Réaligne les probabilités selon l'ordre `classes` (gère une classe absente d'un pli)."""
    proba = np.zeros((len(X), len(classes)))
    raw = pipeline.predict_proba(X)
    index = {label: i for i, label in enumerate(pipeline.classes_)}
    for j, label in enumerate(classes):
        if label in index:
            proba[:, j] = raw[:, index[label]]
    return proba


def _evaluate(pipeline, X, y, task, classes, positive, prediction=None):
    proba = None
    if task == CLASSIFICATION:
        proba = _align_proba(pipeline, X, classes)
        # Cohérence stricte entre prédiction et argmax(proba) dans l'ordre `classes` en cas d'égalité.
        prediction = np.asarray([classes[i] for i in np.argmax(proba, axis=1)], dtype=object)
    elif prediction is None:
        prediction = pipeline.predict(X)
    return prediction, proba, evaluation.metrics(task, y, prediction, proba, classes, positive)


def train(algorithm, params, data, config, progress=None):
    positive = data.positive if data.positive is not None else config.positive
    pipeline = Pipeline(preparation_steps(data) + algorithm.build(params, config.task, config.seed))
    scores = []
    start = time.perf_counter()
    cv = splitter(data, config)
    folds = list(cv.split(data.X_train, data.y_train))
    for i, (fit_index, check_index) in enumerate(folds):
        if progress:
            progress(i / (len(folds) + 1), f"Validation croisée {i + 1}/{len(folds)}")
        y_fit = data.y_train.iloc[fit_index]
        if config.task == CLASSIFICATION and y_fit.nunique() < 2:
            msg = "Au moins un pli de validation croisée a été ignoré (une seule classe en apprentissage)."
            if msg not in data.warnings:
                data.warnings.append(msg)
            continue
        model = clone(pipeline).fit(data.X_train.iloc[fit_index], y_fit)
        scores.append(_evaluate(model, data.X_train.iloc[check_index], data.y_train.iloc[check_index],
                                config.task, data.classes, positive)[2])
    if not scores:
        raise ValueError("Validation croisée impossible : aucun pli ne contient au moins 2 classes en apprentissage.")
    cv_time = time.perf_counter() - start

    if progress:
        progress(len(folds) / (len(folds) + 1), "Entraînement final et test")
    start = time.perf_counter()
    pipeline.fit(data.X_train, data.y_train)
    fit_time = time.perf_counter() - start
    start = time.perf_counter()
    prediction = pipeline.predict(data.X_test)
    predict_time = time.perf_counter() - start
    prediction, proba, test_metrics = _evaluate(
        pipeline, data.X_test, data.y_test, config.task, data.classes, positive, prediction=prediction
    )
    scores = pd.DataFrame(scores)
    return {
        "key": algorithm.key, "name": algorithm.name, "task": config.task, "params": dict(params),
        "target": config.target, "features": list(config.features), "classes": data.classes,
        "positive": positive, "pipeline": pipeline, "metrics": test_metrics,
        "cv": pd.DataFrame({"Métrique": scores.columns, "Moyenne": scores.mean().values,
                            "Écart-type": scores.std(ddof=0).values}),
        "folds": len(scores), "fit_time": fit_time, "predict_time": predict_time, "cv_time": cv_time,
        "y_test": data.y_test, "y_pred": prediction, "proba": proba,
        "n_train": len(data.y_train), "n_test": len(data.y_test),
        "details": algorithm.details(pipeline, config.task), "warnings": list(data.warnings),
    }
