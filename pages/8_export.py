import streamlit as st

from modules import comparison, export
from utils import state

st.title("8. Export")
state.require_data()
results = st.session_state.results

st.subheader("Données (CSV)")
a, b = st.columns(2)
if a.button("Préparer les données prétraitées"):
    with st.spinner("Préparation du CSV…"):
        st.session_state.export_csv = (st.session_state.version, export.csv_bytes(st.session_state.data))
export_csv = st.session_state.get("export_csv")
if export_csv and export_csv[0] == st.session_state.version:
    a.download_button("⬇️ donnees_pretraitees.csv", export_csv[1],
                      "donnees_pretraitees.csv", "text/csv", on_click="ignore")

if not st.session_state.steps:
    b.download_button("⬇️ Journal du prétraitement", b"", "journal_pretraitement.csv",
                      "text/csv", disabled=True, on_click="ignore")
    b.caption("Aucune opération de prétraitement appliquée.")
else:
    b.download_button("⬇️ Journal du prétraitement", export.csv_bytes(state.log_table()),
                      "journal_pretraitement.csv", "text/csv", on_click="ignore")
if results:
    st.download_button("⬇️ Comparaison des algorithmes", export.csv_bytes(comparison.table(results)),
                       "comparaison.csv", "text/csv", on_click="ignore")

st.subheader("Rapport PDF")
pdf_tag = (st.session_state.version, st.session_state.signature, tuple(results))
if st.button("📄 Générer le rapport"):
    try:
        with st.spinner("Génération du PDF…"):
            data = st.session_state.data
            info = {"Fichier": st.session_state.name,
                    "Données brutes": f"{len(st.session_state.raw)} lignes × {st.session_state.raw.shape[1]} colonnes",
                    "Après prétraitement": f"{len(data)} lignes × {data.shape[1]} colonnes"}
            st.session_state.pdf = export.pdf_report(info, state.log_table(), results)
            st.session_state._pdf_tag = pdf_tag
    except Exception as error:
        st.error(f"Rapport impossible : {error}")
if st.session_state.pdf and st.session_state.get("_pdf_tag") in (None, pdf_tag):
    st.download_button("⬇️ rapport.pdf", st.session_state.pdf, "rapport.pdf",
                       "application/pdf", on_click="ignore")

st.subheader("Modèle entraîné (.pkl)")
if not results:
    st.info("Exécutez un algorithme pour exporter son modèle.")
else:
    if st.session_state.get("w_export_model") not in results:
        st.session_state.w_export_model = list(results)[-1]
    key = st.selectbox("Modèle", list(results), format_func=lambda k: results[k]["name"],
                       key="w_export_model", persist_state="session")
    if st.button("📦 Préparer le modèle (.pkl)"):
        with st.spinner("Sérialisation du modèle…"):
            st.session_state.export_pkl = (
                st.session_state.signature,
                key,
                export.model_bytes(results[key]),
            )
            st.session_state._export_pkl_ref = results[key]
    export_pkl = st.session_state.get("export_pkl")
    if (
        export_pkl
        and export_pkl[0] == st.session_state.signature
        and export_pkl[1] == key
        and st.session_state.get("_export_pkl_ref") in (None, results[key])
    ):
        st.download_button(f"⬇️ modele_{key}.pkl", export_pkl[2], f"modele_{key}.pkl",
                           "application/octet-stream", on_click="ignore")
    st.caption("À recharger avec joblib.load depuis le dossier du projet ; n'ouvrez que vos propres fichiers .pkl.")
