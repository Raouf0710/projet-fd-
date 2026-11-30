import streamlit as st

from modules import data_analysis as da
from modules import preprocessing as pp
from utils import state, ui

st.title("3. Prétraitement")
state.require_data()
data = st.session_state.data


def column_summary(df, column):
    kind, note = da.column_type(df[column])
    st.caption(f"Type : **{kind}** {('· ' + note) if note else ''}  \n"
               f"Manquantes : {int(df[column].isna().sum())} · valeurs différentes : {df[column].nunique()}")


def keep_valid(key, options, default):
    """Initialise un widget et corrige une valeur devenue impossible."""
    if key not in st.session_state or st.session_state[key] not in options:
        st.session_state[key] = default


def _sync_auto_target():
    chosen = st.session_state.get("w_auto_target")
    if chosen is not None and chosen in st.session_state.raw.columns:
        st.session_state["w_target"] = chosen


def apply(action):
    try:
        action()
    except Exception as error:
        st.error(str(error))
    else:
        st.rerun()


automatic, manual, journal = st.tabs(["⚡ Automatique", "🛠️ Manuel (par colonne)", "📋 Journal"],
                                     key="prep_tabs", on_change="rerun")

with automatic:
    st.write("Chaque colonne est traitée selon son type : nettoyage, valeurs manquantes, "
             "codification et normalisation.")
    st.info("Le prétraitement automatique repart des données brutes et remplace les opérations déjà "
            "appliquées. Vous pouvez ensuite ajouter des opérations manuelles.")
    raw = st.session_state.raw
    left, right = st.columns(2)
    options = list(raw.columns)
    default_target = st.session_state.get("w_target")
    keep_valid("w_auto_target", [None, *options], default_target if default_target in options else options[-1])
    target = left.selectbox("Colonne cible (à ne pas transformer)", [None, *options], key="w_auto_target",
                            format_func=lambda c: "Aucune" if c is None else c,
                            on_change=_sync_auto_target, persist_state="session")
    methods = {"minmax": "Min-Max [0 ; 1]", "zscore": "Z-score", "robust": "Robuste",
               "decimal_scaling": "Échelle décimale", "none": "Aucune"}
    normalization = right.selectbox("Normalisation des variables numériques", list(methods),
                                    format_func=methods.get, key="w_auto_norm", persist_state="session")
    st.session_state.setdefault("w_auto_duplicates", True)
    st.session_state.setdefault("w_auto_encode", True)
    st.session_state.setdefault("w_auto_missing", 60)
    duplicates = left.checkbox("Supprimer les doublons", key="w_auto_duplicates", persist_state="session")
    encode = left.checkbox("Encoder les variables nominales", key="w_auto_encode", persist_state="session")
    cap = left.checkbox("Écrêter les valeurs aberrantes (IQR)", key="w_auto_cap", persist_state="session")
    threshold = right.slider("Supprimer une colonne si elle manque à plus de (%)", 10, 95, key="w_auto_missing", persist_state="session")

    if st.button("🚀 Prétraiter automatiquement", type="primary"):
        def run():
            with st.spinner("Prétraitement de toutes les colonnes…"):
                steps = pp.auto_steps(raw, target, normalization, cap, duplicates, encode, threshold / 100)
                state.add_steps(steps, from_raw=True)
            state.flash("success", f"Prétraitement terminé : {len(steps)} opération(s) appliquée(s)."
                        if steps else "Aucune opération nécessaire.")
        apply(run)

with manual:
    left, right = st.columns([1, 2])
    with left:
        keep_valid("w_column", list(data.columns), data.columns[0])
        column = st.selectbox("Colonne", data.columns, key="w_column", persist_state="session")
        column_summary(data, column)
        families = list(dict.fromkeys(o["family"] for o in pp.OPERATIONS.values()))
        keep_valid("w_family", families, families[0])
        family = st.selectbox("Famille d'opérations", families, key="w_family", persist_state="session")
        operations = [k for k, o in pp.OPERATIONS.items() if o["family"] == family]
        keep_valid("w_manual_op", operations, operations[0])
        op = st.selectbox("Opération", operations, format_func=lambda k: pp.OPERATIONS[k]["label"],
                          key="w_manual_op", persist_state="session")
        info = pp.OPERATIONS[op]
        whole = False
        if info["dataset"]:
            if st.session_state.get("w_manual_whole_op") != op:
                st.session_state.w_manual_whole = (op == "drop_duplicates")
                st.session_state.w_manual_whole_op = op
            whole = st.checkbox("Appliquer à tout le jeu de données (toutes les colonnes)",
                                key="w_manual_whole", persist_state="session")
        else:
            st.session_state.w_manual_whole_op = None
        params = ui.param_widgets(info["params"], f"op_{op}")
        target_cols = {st.session_state.get("w_auto_target"), st.session_state.get("w_target")} - {None}
        target_note = None
        if not whole and column in target_cols and not info["row"] and op not in pp.TARGET_OPERATIONS:
            allowed = ", ".join(f"{pp.OPERATIONS[k]['label']} ({k})"
                                for k in pp.OPERATIONS if k in pp.TARGET_OPERATIONS)
            target_note = (f"« {column} » est sélectionnée comme variable cible : lors de la modélisation, "
                           f"seules les opérations suivantes lui sont appliquées : {allowed}.")
            st.warning(target_note)
        if st.button("Appliquer", type="primary"):
            def run():
                state.add_steps([pp.make_step(op, None if whole else column, **params)])
                state.flash("success", f"{info['label']} : {st.session_state.log[-1]['Effet']}.")
                if target_note:
                    state.flash("warning", target_note)
            apply(run)
    with right:
        st.markdown(f"**Aperçu de « {column} »**")
        ui.table(data[[column]], limit=15)
        if st.session_state.steps:
            last = st.session_state.log[-1]
            st.caption(f"Dernière opération : {last['Opération']} sur {last['Colonne']} ({last['Effet']})")

with journal:
    if not st.session_state.steps:
        st.info("Aucune opération appliquée.")
    else:
        ui.table(state.log_table(), hide_index=True)

left, right, _ = st.columns([1, 1, 3])
if left.button("↩️ Annuler la dernière opération", disabled=not st.session_state.steps):
    apply(state.undo)
if right.button("🔄 Réinitialiser", disabled=not st.session_state.steps):
    apply(state.reset)

st.subheader("Données après prétraitement")
ui.shape_metrics(st.session_state.data)
ui.table(st.session_state.data, limit=200)
st.caption("À l'entraînement, les paramètres (moyennes, min/max, modalités…) sont recalculés sur le jeu "
           "d'apprentissage uniquement ; les valeurs peuvent donc différer légèrement de cet aperçu.")
st.page_link("pages/4_modelisation.py", label="Passer à la modélisation", icon=":material/arrow_forward:")
