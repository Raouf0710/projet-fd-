import streamlit as st

from modules import comparison, evaluation, export
from modules.algorithms.base import CLASSIFICATION
from utils import state

st.title("6. Comparaison des algorithmes")
state.require_results()
results = st.session_state.results
st.caption("Seuls les algorithmes déjà exécutés sur la même configuration (données, cible, variables, "
           "découpage) sont comparés.")
if len(results) < 2:
    st.info("Un seul algorithme a été exécuté. Lancez-en au moins un autre pour une vraie comparaison.")

summary = comparison.table(results)
metrics = comparison.metric_names(results)
task = next(iter(results.values()))["task"]
default = "F1-score" if task == CLASSIFICATION else "RMSE"
if st.session_state.get("w_criterion") not in metrics:
    st.session_state.w_criterion = default
criterion = st.selectbox("Critère de choix du meilleur algorithme", metrics, key="w_criterion", persist_state="session")
winners = comparison.best(summary, criterion)
if winners and len(results) > 1:
    label = "Meilleur algorithme" if len(winners) == 1 else "Algorithmes à égalité"
    st.success(f"🏆 {label} selon **{criterion}** : {', '.join(winners)}")

st.dataframe(comparison.highlighted(summary, metrics), hide_index=True, width="stretch")
st.download_button("⬇️ Tableau comparatif (CSV)", export.csv_bytes(summary), "comparaison.csv", "text/csv",
                   on_click="ignore")

for figure in comparison.bar_figures(summary, metrics):
    st.plotly_chart(figure)
left, right = st.columns(2)
left.plotly_chart(comparison.cv_figure(results, criterion))
right.plotly_chart(comparison.time_figure(summary))

if task == CLASSIFICATION:
    classes = next(iter(results.values()))["classes"]
    st.subheader("Courbes ROC superposées")
    label = next(iter(results.values()))["positive"]
    if len(classes) > 2:
        if st.session_state.get("w_cmp_roc_class") not in classes:
            st.session_state.w_cmp_roc_class = label if label in classes else classes[0]
        label = st.selectbox("Classe (one-vs-rest)", classes, key="w_cmp_roc_class", persist_state="session")
    series = []
    for result in results.values():
        for c in evaluation.roc_curves(result["y_test"], result["proba"], classes, label):
            if c["classe"] == label:
                series.append((result["name"], c["fpr"], c["tpr"], c["auc"]))
    if series:
        st.plotly_chart(evaluation.roc_figure(series, f"ROC – classe « {label} »"))
    else:
        st.info("Courbe indisponible pour cette classe.")
    st.subheader("Matrices de confusion")
    items = list(results.values())
    for start in range(0, len(items), 2):
        for column, result in zip(st.columns(2), items[start:start + 2]):
            matrix = evaluation.confusion(result["y_test"], result["y_pred"], classes)
            column.plotly_chart(evaluation.confusion_figure(matrix, classes, title=result["name"]),
                                key=f"matrix_{result['key']}")

c1, c2 = st.columns(2)
c1.page_link("pages/7_prediction.py", label="Faire une prédiction", icon=":material/arrow_forward:")
c2.page_link("pages/8_export.py", label="Exporter les résultats", icon=":material/download:")
