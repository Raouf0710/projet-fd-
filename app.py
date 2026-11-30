"""Point d'entrée : streamlit run app.py"""
import streamlit as st

from utils import state, ui

st.set_page_config(page_title="Fouille de données", page_icon="📊", layout="wide")
state.init()

page = st.navigation([
    st.Page("pages/0_accueil.py", title="Accueil", icon=":material/home:", default=True),
    st.Page("pages/1_import.py", title="1. Import", icon=":material/upload_file:"),
    st.Page("pages/2_analyse.py", title="2. Analyse", icon=":material/query_stats:"),
    st.Page("pages/3_pretraitement.py", title="3. Prétraitement", icon=":material/tune:"),
    st.Page("pages/4_modelisation.py", title="4. Modélisation", icon=":material/model_training:"),
    st.Page("pages/5_resultats.py", title="5. Résultats", icon=":material/monitoring:"),
    st.Page("pages/6_comparaison.py", title="6. Comparaison", icon=":material/compare_arrows:"),
    st.Page("pages/7_prediction.py", title="7. Prédiction", icon=":material/psychology:"),
    st.Page("pages/8_export.py", title="8. Export", icon=":material/download:"),
])

# Une exécution interrompue par un changement de page ne doit pas bloquer l'interface.
if not page.title.startswith("4."):
    st.session_state.running = None

with st.sidebar:
    st.markdown("### Avancement")
    for label, done in state.progress_steps():
        st.write(("✅ " if done else "⬜ ") + label)
    if st.session_state.raw is not None:
        data = st.session_state.data
        st.caption(f"📄 {st.session_state.name} · {len(data)} lignes × {data.shape[1]} colonnes")
        if st.session_state.results:
            st.caption("Algorithmes exécutés : " +
                       ", ".join(r["name"] for r in st.session_state.results.values()))
    st.caption("Thème clair / sombre : menu ⋮ en haut à droite → Settings.")

ui.show_messages()
page.run()
