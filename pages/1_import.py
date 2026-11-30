import streamlit as st

from modules import data_loader as dl
from utils import state, ui

st.title("1. Import du jeu de données")
file = st.file_uploader("Fichier de données", help="CSV, TSV, TXT, DATA, Excel, ODS, JSON, ARFF, Parquet, "
                        "Feather, SQLite, XML, Stata, SAS — éventuellement compressé (zip, gz, bz2, xz).")

if file is not None:
    content = file.getvalue()
    options = {}
    try:
        name = file.name
        with st.expander("Options de lecture (détection automatique par défaut)"):
            if dl.extension(name) == "zip":
                options["member"] = st.selectbox("Fichier dans l'archive", dl.zip_members(content))
            choices = dl.list_choices(name, content) if dl.extension(name) != "zip" else \
                dl.list_choices(*dl.unpack(name, content, options["member"]))
            if choices:
                options["choice"] = st.selectbox("Feuille / table", choices)
            left, middle, right = st.columns(3)
            separators = {"Automatique": None, "Virgule": ",", "Point-virgule": ";", "Tabulation": "\t",
                          "Barre |": "|", "Espaces": r"\s+"}
            options["sep"] = separators[left.selectbox("Séparateur (fichiers texte)", list(separators))]
            encodings = ["Automatique", "utf-8", "utf-8-sig", "cp1252", "latin-1", "utf-16"]
            encoding = middle.selectbox("Encodage", encodings)
            options["encoding"] = None if encoding == "Automatique" else encoding
            headers = {"Automatique": None, "Oui": True, "Non": False}
            options["header"] = headers[right.selectbox("Première ligne = noms des colonnes", list(headers))]
            limit = st.number_input("Nombre maximal de lignes à lire (0 = tout)", 0, step=10_000)
            options["nrows"] = int(limit) or None

        if st.button("📥 Importer le dataset", type="primary"):
            with st.spinner("Lecture du fichier…"):
                df, notes = dl.load_dataset(name, content, **options)
            state.set_dataset(df, name, notes)
            state.flash("success", f"« {name} » importé : {len(df)} lignes, {df.shape[1]} colonnes.")
            st.rerun()
    except Exception as error:
        st.error(f"Impossible de lire ce fichier : {error}")
        st.caption("Essayez de modifier les options de lecture ci-dessus.")

if st.session_state.raw is not None:
    st.subheader(f"Jeu de données chargé : {st.session_state.name}")
    for note in st.session_state.notes:
        st.caption(note)
    ui.shape_metrics(st.session_state.raw)
    ui.table(st.session_state.raw)
    st.page_link("pages/2_analyse.py", label="Passer à l'analyse", icon=":material/arrow_forward:")
