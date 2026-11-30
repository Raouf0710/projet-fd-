import streamlit as st

from modules import prediction
from utils import state

st.title("7. Prédiction d'une nouvelle observation")
state.require_results()
results = st.session_state.results

key = st.selectbox("Modèle", list(results), format_func=lambda k: results[k]["name"])
result = results[key]
st.caption("Saisissez les valeurs d'origine : le prétraitement est appliqué automatiquement. "
           "Dans les listes, « (manquant) » représente une valeur absente.")

values = {}
with st.form("observation"):
    columns = st.columns(3)
    for i, field in enumerate(prediction.input_schema(st.session_state.raw, result["features"])):
        name = field["name"]
        widget_key = f"obs_{st.session_state.version}_{name}"
        with columns[i % 3]:
            if field["kind"] == "number":
                values[name] = st.number_input(name, value=field["default"], help=field["help"],
                                               format="%g", key=widget_key)
            elif field["kind"] == "choice":
                options = [*field["options"], None]
                values[name] = st.selectbox(
                    name, options, index=options.index(field["default"]), key=widget_key,
                    format_func=lambda v: "(manquant)" if v is None else str(v))
            else:
                values[name] = st.text_input(name, value=field["default"], key=widget_key)
    submitted = st.form_submit_button("🔮 Prédire", type="primary")

if submitted:
    try:
        predicted, probabilities = prediction.predict(result, values)
    except Exception as error:
        st.error(f"Prédiction impossible : {error}")
    else:
        text = f"{predicted:.4f}" if probabilities is None else str(predicted)
        st.success(f"Prédiction de **{result['target']}** : **{text}**")
        if probabilities is not None:
            st.bar_chart(probabilities, x="Classe", y="Probabilité")
            st.dataframe(probabilities, hide_index=True, width="stretch")
