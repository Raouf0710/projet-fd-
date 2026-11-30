import plotly.express as px
import streamlit as st

from modules import data_analysis as da
from utils import state, ui

PLOT_ROWS = 50_000


@st.cache_data(show_spinner="Analyse du jeu de données…", max_entries=6)
def analyse(_df, key):
    return da.profile(_df), da.numeric_stats(_df), da.categorical_stats(_df)


st.title("2. Analyse du jeu de données")
state.require_data()

source = st.radio("Données analysées", ["Brutes", "Prétraitées"], horizontal=True, key="w_analyse_source",
                  persist_state="session")
df = st.session_state.raw if source == "Brutes" else st.session_state.data
profile, numbers, categories = analyse(df, f"{st.session_state.version}-{source}")
ui.shape_metrics(df)

tabs = st.tabs(["Variables", "Statistiques", "Valeurs manquantes", "Distributions", "Corrélations", "Aperçu"],
               key="analyse_tabs", on_change="rerun")
with tabs[0]:
    counts = profile["Type détecté"].value_counts().reset_index()
    counts.columns = ["Type", "Nombre"]
    left, right = st.columns([3, 1])
    with left:
        ui.table(profile, hide_index=True)
    with right:
        st.dataframe(counts, hide_index=True, width="stretch")
with tabs[1]:
    st.subheader("Variables numériques")
    if numbers.empty:
        st.info("Aucune variable numérique.")
    else:
        ui.table(numbers, hide_index=True)
    st.subheader("Autres variables")
    if categories.empty:
        st.info("Aucune variable catégorielle, booléenne ou date.")
    else:
        ui.table(categories, hide_index=True)
with tabs[2]:
    missing = profile[profile["Manquantes"] > 0]
    if missing.empty:
        st.success("Aucune valeur manquante.")
    else:
        st.plotly_chart(px.bar(missing, x="Colonne", y="% manquantes", hover_data=["Manquantes"]))
with tabs[3]:
    column = st.selectbox("Variable", df.columns)
    if df[column].dropna().empty:
        st.info("Aucune valeur non manquante dans cette colonne.")
    else:
        sample = df[[column]]
        if len(sample) > PLOT_ROWS:
            sample = sample.sample(PLOT_ROWS, random_state=0)
            st.caption(f"Graphiques sur un échantillon de {PLOT_ROWS} lignes.")
        if column in da.numeric_columns(df):
            left, right = st.columns(2)
            left.plotly_chart(px.histogram(sample, x=column, nbins=40, title="Histogramme"))
            right.plotly_chart(px.box(sample, y=column, title="Boîte à moustaches"))
        else:
            frequencies = df[column].astype(str).where(df[column].notna()).value_counts().head(30).reset_index()
            frequencies.columns = ["Modalité", "Effectif"]
            figure = px.bar(frequencies, x="Modalité", y="Effectif", title="30 modalités les plus fréquentes")
            figure.update_xaxes(type="category")
            st.plotly_chart(figure)
with tabs[4]:
    non_const = [c for c in da.numeric_columns(df) if df[c].nunique(dropna=True) > 1]
    if len(non_const) < 2:
        st.info("Il faut au moins deux variables numériques non constantes.")
    else:
        if len(non_const) > 40:
            st.caption(f"Affichage des 40 premières variables numériques non constantes (sur {len(non_const)}).")
        columns = non_const[:40]
        matrix = df[columns].astype("float64").corr()
        st.plotly_chart(px.imshow(matrix, zmin=-1, zmax=1, color_continuous_scale="RdBu_r",
                                  text_auto=".2f" if len(columns) <= 15 else False,
                                  height=max(450, 22 * len(columns))))
with tabs[5]:
    ui.table(df)

st.page_link("pages/3_pretraitement.py", label="Passer au prétraitement", icon=":material/arrow_forward:")
