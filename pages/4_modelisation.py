import json
import uuid

import pandas as pd
import streamlit as st

from modules import data_analysis as da
from modules import elbow, training
from modules.algorithms import registry
from modules.algorithms.base import CLASSIFICATION, REGRESSION
from modules import preprocessing as pp
from utils import state, ui

st.title("4. Modélisation")
state.require_data()
raw, data, steps = st.session_state.raw, st.session_state.data, st.session_state.steps
busy = st.session_state.running is not None


def start(job):
    st.session_state.running = job


def keep_valid(key, options, default):
    """Initialise un widget et corrige une valeur devenue impossible."""
    if key not in st.session_state or st.session_state[key] not in options:
        st.session_state[key] = default


def _sync_target():
    st.session_state["w_auto_target"] = st.session_state["w_target"]


# ---------------- 1. Cible et découpage ----------------
st.subheader("Cible, variables et découpage")
dropped = {s["column"] for s in steps if s["op"] == "drop_column"}
available = [c for c in raw.columns if c not in dropped]
if not available:
    st.error("Toutes les colonnes d'origine ont été supprimées : réinitialisez le prétraitement.")
    st.stop()
suggested = st.session_state.get("w_auto_target")
keep_valid("w_target", available, suggested if suggested in available else available[-1])
left, right = st.columns(2)
target = left.selectbox("Variable cible", available, key="w_target", disabled=busy,
                        on_change=_sync_target, persist_state="session")

task_key = f"w_task_{target}"
task_ver_key = f"w_task_ver_{target}"
if task_key not in st.session_state or st.session_state.get(task_ver_key) != st.session_state.version:
    st.session_state[task_key] = training.default_task(training.target_values(raw, data, steps, target))
    st.session_state[task_ver_key] = st.session_state.version
labels = {CLASSIFICATION: "Classification", REGRESSION: "Régression (cible numérique)"}
task = right.radio("Type de problème", list(labels), format_func=labels.get, key=task_key,
                   horizontal=True, disabled=busy, persist_state="session")

candidates = [c for c in available if c != target]
features_key = f"w_features_{target}"
prev_dropped_key = f"w_prev_dropped_{target}"
ignored = (da.ID, da.TEXT, da.CONSTANT, da.EMPTY)
if features_key not in st.session_state:
    st.session_state[features_key] = [c for c in candidates if da.column_type(raw[c])[0] not in ignored]
else:
    restored = st.session_state.get(prev_dropped_key, set()) - dropped
    current = set(st.session_state[features_key])
    for col in restored:
        if col in candidates and da.column_type(raw[col])[0] not in ignored:
            current.add(col)
    st.session_state[features_key] = [c for c in candidates if c in current]
st.session_state[prev_dropped_key] = set(dropped)
if len(candidates) > 30:
    n_sel = len(st.session_state[features_key])
    with st.expander(f"Variables explicatives ({n_sel} / {len(candidates)} sélectionnées)", expanded=False):
        features = st.multiselect(
            "Variables explicatives", candidates, key=features_key, disabled=busy,
            persist_state="session", label_visibility="collapsed",
            help="Les identifiants, textes libres et colonnes constantes sont exclus par défaut. "
                 "Les opérations de prétraitement sont appliquées automatiquement.",
        )
else:
    features = st.multiselect("Variables explicatives", candidates, key=features_key, disabled=busy, persist_state="session",
                              help="Les identifiants, textes libres et colonnes constantes sont exclus par défaut. "
                                   "Les opérations de prétraitement sont appliquées automatiquement.")
expanded = list(dict.fromkeys(
    s["column"] for s in steps
    if s["op"] in ("onehot", "binary_encode", "datetime_parts") and s["column"] in candidates
))
if expanded:
    cols_text = ", ".join(f"« {col} »" for col in expanded[:5]) + ("…" if len(expanded) > 5 else "")
    st.caption(f"Les colonnes {cols_text} apparaissent sous leur nom d'origine : "
               "leur encodage ou décomposition (one-hot, binaire, dates) est rejoué automatiquement à l'entraînement.")

for key, value in (("w_test", 20), ("w_folds", 5), ("w_seed", 20), ("w_stratify", True),
                   ("w_max_rows", 50_000)):
    st.session_state.setdefault(key, value)
a, b, c, d = st.columns(4)
test_size = a.slider("Jeu de test (%)", 10, 50, key="w_test", disabled=busy, persist_state="session")
folds = b.slider("Plis de validation croisée", 2, 10, key="w_folds", disabled=busy, persist_state="session")
seed = c.number_input("Graine aléatoire", 0, 10_000, key="w_seed", disabled=busy, persist_state="session",
                      help="Fixe le hasard (découpage apprentissage/test, plis CV, poids initiaux) pour "
                           "reproduire exactement les mêmes résultats d'une exécution à l'autre.")
max_rows = d.number_input("Lignes maximales (0 = toutes)", 0, step=10_000, key="w_max_rows", disabled=busy, persist_state="session",
                          help="Un échantillon accélère les calculs sur les gros jeux de données.")

positive, stratify = None, False
if task == CLASSIFICATION:
    stratify = st.checkbox("Découpage stratifié", key="w_stratify", disabled=busy, persist_state="session")
    values = training.target_values(raw, data, steps, target).dropna()
    if values.nunique() == 2:
        classes = training.class_labels(pp.as_text(values))
        positive_key = f"w_positive_{target}"
        keep_valid(positive_key, classes, classes[-1])
        positive = st.selectbox("Classe positive (Precision, Recall, F1, ROC)", classes,
                                key=positive_key, disabled=busy, persist_state="session")

config = training.Config(target, features, task, test_size / 100, int(seed), stratify, folds,
                         int(max_rows), positive)
signature = config.signature(st.session_state.version)
if st.session_state.results and st.session_state.signature != signature:
    st.warning("La configuration a changé : le prochain lancement effacera les résultats précédents, "
               "qui ne seraient plus comparables.")

# ---------------- 2. Algorithme ----------------
st.subheader("Algorithme")
algorithms = {k: a for k, a in registry().items() if task in a.tasks}
keep_valid("w_algo", list(algorithms), next(iter(algorithms)))
key = st.selectbox("Choisir un algorithme", list(algorithms), format_func=lambda k: algorithms[k].name,
                   key="w_algo", disabled=busy, persist_state="session")
algorithm = algorithms[key]
if task == REGRESSION:
    st.caption("Naive Bayes et C4.5 sont réservés à la classification.")
else:
    st.caption("La régression linéaire multiple est réservée à la régression (cible numérique).")
scaled = any(pp.OPERATIONS[s["op"]]["family"] == "Normalisation" and s["column"] != target for s in steps)
defaults = {"scale": False} if scaled and key == "knn" else None
params = ui.param_widgets(algorithm.params(task), f"w_p_{key}_{task}_{int(scaled)}", busy, defaults)

# ---------------- 3. Choix de k ----------------
ready = True
if algorithm.needs_k:
    st.markdown("#### Étape obligatoire : choisir k")
    st.session_state.setdefault("w_k_max", 30)
    k_max = st.slider("k maximal à tester", 5, 100, key="w_k_max", disabled=busy, persist_state="session")
    search_id = json.dumps([signature, params, k_max], sort_keys=True)
    st.button("📉 Tracer la courbe d'Elbow et la courbe d'erreur", on_click=start, args=("k",), disabled=busy)
    search = st.session_state.ksearch
    ready = search is not None and search["id"] == search_id
    if not ready:
        if search is not None:
            st.warning("Configuration modifiée : retracez les courbes pour mettre à jour k.")
        else:
            st.info("Tracez les courbes avec la configuration actuelle pour pouvoir lancer K-NN.")
    else:
        for note in search["notes"]:
            st.caption(note)
        left, right = st.columns(2)
        left.plotly_chart(elbow.elbow_figure(search))
        right.plotly_chart(elbow.error_figure(search))
        st.markdown(f"**Comparaison des deux méthodes** (validation croisée à {search['folds']} plis, "
                    "jeu d'apprentissage uniquement)")
        st.dataframe(elbow.comparison_table(search), hide_index=True, width="stretch")
        st.success(f"k suggéré : **{search['recommended']}** — {search['reason']}")
        with st.expander("Erreurs pour chaque k"):
            st.dataframe(search["table"], hide_index=True, width="stretch")
        limit = len(search["table"])
        # La clé dépend du calcul : de nouvelles courbes réinitialisent k à la valeur suggérée.
        k_key = f"w_k_{search['stamp']}"
        keep_valid(k_key, range(1, limit + 1), search["recommended"])
        params_k = st.number_input("k utilisé pour K-NN", 1, limit, key=k_key, disabled=busy, persist_state="session")

# ---------------- 4. Exécution ----------------
st.button(f"▶️ Lancer {algorithm.name}", type="primary", on_click=start, args=("train",),
          disabled=busy or not ready or not features)
progress_slot = st.empty()

if st.session_state.signature == signature and key in st.session_state.results and not busy:
    result = st.session_state.results[key]
    st.markdown(f"**Dernier résultat de {result['name']}**")
    for column, (name, value) in zip(st.columns(len(result["metrics"])), result["metrics"].items()):
        column.metric(name, "—" if pd.isna(value) else f"{value:.4f}")
    st.page_link("pages/5_resultats.py", label="Voir tous les résultats", icon=":material/arrow_forward:")

# Le travail est exécuté après l'affichage : tous les widgets ci-dessus sont alors désactivés.
if busy:
    job = st.session_state.running
    try:
        with progress_slot.container():
            bar = st.progress(0.0, "Préparation des données…")
            prepared = training.prepare(raw, data, steps, config)
            if job == "k":
                with st.spinner("Calcul des courbes pour chaque k…"):
                    search = elbow.k_search(prepared, config, k_max, params["weights"], params["metric"],
                                            params["scale"])
                st.session_state.ksearch = {**search, "id": search_id, "stamp": uuid.uuid4().hex}
            else:
                if algorithm.needs_k:
                    params["n_neighbors"] = int(params_k)
                with st.spinner(f"{algorithm.name} en cours d'exécution…"):
                    result = training.train(algorithm, params, prepared, config, bar.progress)
                if st.session_state.signature != signature:
                    st.session_state.results = {}
                st.session_state.signature = signature
                st.session_state.results[key] = result
                st.session_state.pdf = None
                state.flash("success", f"{algorithm.name} terminé en "
                            f"{result['cv_time'] + result['fit_time'] + result['predict_time']:.2f} s.")
                for note in result["warnings"]:
                    state.flash("warning", note)
    except Exception as error:
        state.flash("error", f"Exécution impossible : {error}")
    finally:
        st.session_state.running = None
    st.rerun()
