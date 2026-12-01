import streamlit as st

st.title("📊 Projet de fouille de données")
st.write("Importez un jeu de données tabulaire, analysez-le, prétraitez-le, puis comparez les algorithmes.")

cards = [
    ("1. Import", "CSV, Excel, JSON, ARFF, Parquet, SQLite…"),
    ("2. Analyse", "Types des variables, statistiques, graphiques"),
    ("3. Prétraitement", "Automatique ou manuel, colonne par colonne"),
    ("4. Modélisation", "K-NN, Naive Bayes, C4.5, CART, régressions, MLP"),
    ("5. Résultats", "Métriques, matrice de confusion, ROC"),
    ("6. Comparaison", "Tableau, graphiques, meilleur algorithme"),
    ("7. Prédiction", "Tester une nouvelle observation"),
    ("8. Export", "CSV, PDF, modèle entraîné"),
]
for start in range(0, len(cards), 4):
    for column, (title, text) in zip(st.columns(4), cards[start:start + 4]):
        with column.container(border=True, height=130):
            st.markdown(f"**{title}**")
            st.caption(text)

st.page_link("pages/1_import.py", label="Commencer", icon=":material/arrow_forward:")
