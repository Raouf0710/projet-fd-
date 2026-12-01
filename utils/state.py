"""Gestion de st.session_state : jeu de données, prétraitement et résultats."""
import uuid

import pandas as pd
import streamlit as st

from modules import preprocessing as pp

DEFAULTS = {
    "raw": None, "data": None, "name": None, "notes": [], "version": None,
    "steps": [], "log": [], "results": {}, "signature": None, "ksearch": None,
    "running": None, "flash": [], "pdf": None, "last_upload": None,
    "dropped_history": set(),
}


def init():
    for key, value in DEFAULTS.items():
        if key not in st.session_state:
            st.session_state[key] = value.copy() if isinstance(value, (list, dict, set)) else value


def flash(kind, message):
    """Message affiché au prochain rafraîchissement."""
    st.session_state.flash.append((kind, message))


def _drop_prefixes(*prefixes):
    for key in list(st.session_state.keys()):
        if str(key).startswith(prefixes):
            del st.session_state[key]


def invalidate():
    """Les anciens résultats ne sont plus comparables après un changement de données."""
    if st.session_state.results:
        flash("warning", "Les données ont changé : les résultats précédents ont été effacés.")
    st.session_state.results = {}
    st.session_state.signature = None
    st.session_state.ksearch = None
    st.session_state.pdf = None
    _drop_prefixes("_pred_", "obs_", "export_", "_pdf_")
    st.session_state.version = uuid.uuid4().hex


def set_dataset(df, name, notes):
    _drop_prefixes("w_", "_pred_", "obs_", "export_", "_pdf_")
    st.session_state.results = {}
    invalidate()
    st.session_state.update(raw=df, data=df, name=name, notes=notes, steps=[], log=[], dropped_history=set())


def _entry(step, message):
    return {"Colonne": step["column"] or "(tout le jeu)", "Opération": pp.describe(step), "Effet": message}


def add_steps(steps, from_raw=False):
    """Applique des étapes ; rien n'est modifié si l'une d'elles échoue."""
    start = st.session_state.raw if from_raw else st.session_state.data
    data, messages = pp.run_steps(start, steps)
    previous = [] if from_raw else st.session_state.steps
    log = [] if from_raw else st.session_state.log
    invalidate()
    st.session_state.data = data
    st.session_state.steps = previous + list(steps)
    st.session_state.log = log + [_entry(s, m) for s, m in zip(steps, messages)]


def undo():
    add_steps(st.session_state.steps[:-1], from_raw=True)


def reset():
    add_steps([], from_raw=True)


def log_table():
    return pd.DataFrame(st.session_state.log, columns=["Colonne", "Opération", "Effet"])


def require_data():
    if st.session_state.raw is None:
        st.info("Commencez par importer un jeu de données.")
        st.page_link("pages/1_import.py", label="Aller à l'import", icon=":material/upload_file:")
        st.stop()


def require_results():
    require_data()
    if not st.session_state.results:
        st.info("Aucun algorithme n'a encore été exécuté sur ce jeu de données.")
        st.page_link("pages/4_modelisation.py", label="Aller à la modélisation", icon=":material/model_training:")
        st.stop()


def progress_steps():
    s = st.session_state
    return [("Import", s.raw is not None), ("Prétraitement", bool(s.steps)),
            ("Modélisation", bool(s.results)), ("Comparaison", len(s.results) > 1)]
