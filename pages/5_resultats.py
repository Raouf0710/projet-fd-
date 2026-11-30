import numpy as np
import streamlit as st

from modules import evaluation, export
from modules.algorithms.base import CLASSIFICATION
from utils import state, ui

st.title("5. Résultats")
state.require_results()
results = st.session_state.results

if st.session_state.get("w_result") not in results:
    st.session_state.w_result = list(results)[-1]
key = st.selectbox("Algorithme exécuté", list(results), format_func=lambda k: results[k]["name"], key="w_result", persist_state="session")
result = results[key]
st.caption(f"Cible : **{result['target']}** · apprentissage : {result['n_train']} lignes · "
           f"test : {result['n_test']} lignes · {len(result['features'])} variables")
for note in result["warnings"]:
    st.warning(note)

st.subheader("Métriques sur le jeu de test")
for column, (name, value) in zip(st.columns(len(result["metrics"])), result["metrics"].items()):
    column.metric(name, "—" if np.isnan(value) else f"{value:.4f}")
if result["task"] == CLASSIFICATION:
    st.caption(f"Precision, Recall et F1 calculés pour la classe positive « {result['positive']} »."
               if len(result["classes"]) == 2 else
               "Precision, Recall, F1 et AUC : moyennes pondérées par l'effectif de chaque classe.")
with st.expander("Définitions des métriques"):
    st.markdown(
        "- **Accuracy** : taux de bonnes prédictions.\n"
        "- **Precision** : proportion des prédictions positives qui sont correctes.\n"
        "- **Recall** : proportion des exemples positifs correctement détectés.\n"
        "- **F1-score** : moyenne harmonique entre la précision et le rappel.\n"
        "- **Matrice de confusion** : classifications correctes et incorrectes par classe.\n"
        "- **MAE / MSE / RMSE** : erreurs de régression. **R²** : part de variance expliquée."
        if result["task"] == CLASSIFICATION else
        "- **MAE** : erreur absolue moyenne.\n- **MSE** : erreur quadratique moyenne.\n"
        "- **RMSE** : racine de la MSE.\n- **R²** : part de variance expliquée.")

columns = st.columns(4)
columns[0].metric("Entraînement", f"{result['fit_time']:.3f} s")
columns[1].metric("Prédiction", f"{result['predict_time']:.3f} s")
columns[2].metric("Validation croisée", f"{result['cv_time']:.3f} s")
columns[3].metric("Plis", result["folds"])
st.markdown("**Validation croisée sur le jeu d'apprentissage**")
st.dataframe(result["cv"], hide_index=True, width="stretch")

y_true, y_pred = result["y_test"], result["y_pred"]
if result["task"] == CLASSIFICATION:
    classes = result["classes"]
    left, right = st.columns(2)
    with left:
        normalize = st.toggle("Matrice en pourcentages", key="w_normalize", persist_state="session")
        matrix = evaluation.confusion(y_true, y_pred, classes)
        st.plotly_chart(evaluation.confusion_figure(matrix, classes, normalize))
        if len(classes) == 2:
            negative = classes[0] if result["positive"] == classes[1] else classes[1]
            order = [classes.index(negative), classes.index(result["positive"])]
            tn, fp, fn, tp = matrix[np.ix_(order, order)].ravel()
            st.caption(f"VP = {tp} · VN = {tn} · FP = {fp} · FN = {fn}")
    with right:
        curves = evaluation.roc_curves(y_true, result["proba"], classes, result["positive"])
        if not curves:
            st.info("Courbe ROC indisponible : le jeu de test ne contient qu'une classe.")
        else:
            shown = sorted(curves, key=lambda c: -c["support"])[:10]
            st.plotly_chart(evaluation.roc_figure(
                [(str(c["classe"]), c["fpr"], c["tpr"], c["auc"]) for c in shown],
                "Courbe ROC" + (" (one-vs-rest)" if len(classes) > 2 else "")))
            if len(classes) > 10:
                st.caption("10 classes les plus fréquentes affichées.")
    st.subheader("Rapport par classe")
    st.dataframe(evaluation.report_table(y_true, y_pred, classes), hide_index=True, width="stretch")
else:
    st.plotly_chart(evaluation.predicted_figure(y_true, y_pred))
    left, right = st.columns(2)
    scatter, histogram = evaluation.residual_figures(y_true, y_pred)
    left.plotly_chart(scatter)
    right.plotly_chart(histogram)

st.subheader(f"Détails : {result['name']}")
st.caption("Paramètres : " + (", ".join(f"{k} = {v}" for k, v in result["params"].items()) or "aucun"))
ui.details(result["details"])

st.subheader("Prédictions sur le jeu de test")
predictions = export.test_predictions(result)
ui.table(predictions, limit=200, hide_index=True)
st.download_button("⬇️ Télécharger (CSV)", export.csv_bytes(predictions), f"predictions_{key}.csv", "text/csv",
                   on_click="ignore")
c1, c2, c3 = st.columns(3)
c1.page_link("pages/6_comparaison.py", label="Comparer les algorithmes", icon=":material/arrow_forward:")
c2.page_link("pages/7_prediction.py", label="Faire une prédiction", icon=":material/psychology:")
c3.page_link("pages/8_export.py", label="Exporter les résultats", icon=":material/download:")
