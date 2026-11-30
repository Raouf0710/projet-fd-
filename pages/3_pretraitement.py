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
    st.session_state.setdefault("w_auto_target", options[-1])
    target = left.selectbox("Colonne cible (à ne pas transformer)", [None, *options], key="w_auto_target",
                            format_func=lambda c: "Aucune" if c is None else c, persist_state="session")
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
        if st.session_state.get("w_column") not in data.columns:
            st.session_state.w_column = data.columns[0]
        column = st.selectbox("Colonne", data.columns, key="w_column", persist_state="session")
        column_summary(data, column)
        families = list(dict.fromkeys(o["family"] for o in pp.OPERATIONS.values()))
        family = st.selectbox("Famille d'opérations", families, key="w_family", persist_state="session")
        operations = [k for k, o in pp.OPERATIONS.items() if o["family"] == family]
        op = st.selectbox("Opération", operations, format_func=lambda k: pp.OPERATIONS[k]["label"])
        info = pp.OPERATIONS[op]
        whole = False
        if info["dataset"]:
            whole = st.checkbox("Appliquer à tout le jeu de données (toutes les colonnes)",
                                value=op == "drop_duplicates")
        params = ui.param_widgets(info["params"], f"op_{op}")
        if st.button("Appliquer", type="primary"):
            def run():
                state.add_steps([pp.make_step(op, None if whole else column, **params)])
                state.flash("success", f"{info['label']} : {st.session_state.log[-1]['Effet']}.")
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
