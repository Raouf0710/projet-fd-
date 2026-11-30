import streamlit as st

from modules import comparison, export
from utils import state

st.title("8. Export")
state.require_data()
results = st.session_state.results

st.subheader("Données (CSV)")
a, b = st.columns(2)
if a.button("Préparer les données prétraitées"):
    a.download_button("⬇️ donnees_pretraitees.csv", export.csv_bytes(st.session_state.data),
                      "donnees_pretraitees.csv", "text/csv", on_click="ignore")
b.download_button("⬇️ Journal du prétraitement", export.csv_bytes(state.log_table()),
                  "journal_pretraitement.csv", "text/csv")
if results:
    st.download_button("⬇️ Comparaison des algorithmes", export.csv_bytes(comparison.table(results)),
                       "comparaison.csv", "text/csv")

st.subheader("Rapport PDF")
if st.button("📄 Générer le rapport"):
    try:
        with st.spinner("Génération du PDF…"):
            data = st.session_state.data
            info = {"Fichier": st.session_state.name,
                    "Données brutes": f"{len(st.session_state.raw)} lignes × {st.session_state.raw.shape[1]} colonnes",
                    "Après prétraitement": f"{len(data)} lignes × {data.shape[1]} colonnes"}
            st.session_state.pdf = export.pdf_report(info, state.log_table(), results)
    except Exception as error:
        st.error(f"Rapport impossible : {error}")
if st.session_state.pdf:
    st.download_button("⬇️ rapport.pdf", st.session_state.pdf, "rapport.pdf", "application/pdf")

st.subheader("Modèle entraîné (.pkl)")
if not results:
    st.info("Exécutez un algorithme pour exporter son modèle.")
else:
    key = st.selectbox("Modèle", list(results), format_func=lambda k: results[k]["name"])
    st.download_button(f"⬇️ modele_{key}.pkl", export.model_bytes(results[key]), f"modele_{key}.pkl",
                       "application/octet-stream")
    st.caption("À recharger avec joblib.load depuis le dossier du projet ; n'ouvrez que vos propres fichiers .pkl.")
