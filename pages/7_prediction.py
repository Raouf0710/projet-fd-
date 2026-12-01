import hashlib

import streamlit as st

from modules import data_loader as dl
from modules import export, prediction
from utils import state, ui

_WIDE_THRESHOLD = 24

st.title("7. Prédiction")
state.require_results()
results = st.session_state.results

if st.session_state.get("w_pred_model") not in results:
    st.session_state.w_pred_model = list(results)[-1]
key = st.selectbox(
    "Modèle", list(results), format_func=lambda k: results[k]["name"],
    key="w_pred_model", persist_state="session",
)
result = results[key]

tab_single, tab_batch = st.tabs(
    ["✍️ Observation unique", "📂 Prédiction par lot (fichier)"],
    key="pred_tabs",
    on_change="rerun",
)

with tab_single:
    version = st.session_state.version
    raw = st.session_state.raw
    schema_tag = (version, raw.shape, tuple(result["features"]))
    cached_schema = st.session_state.get("_pred_schema")
    if cached_schema and cached_schema[0] == schema_tag:
        schema = cached_schema[1]
    else:
        schema = prediction.input_schema(raw, result["features"])
        st.session_state._pred_schema = (schema_tag, schema)

    # Conserve toutes les valeurs saisies, même lorsque des variables sont masquées par le filtre.
    store = st.session_state.setdefault(f"obs_values_{version}", {})
    for field in schema:
        name = field["name"]
        store.setdefault(name, field["default"])
        if field["kind"] == "choice" and store[name] not in [*field["options"], None]:
            store[name] = field["default"]

    def _sync_field(field_name, widget_key):
        store[field_name] = st.session_state[widget_key]

    st.caption("Saisissez les valeurs d'origine : le prétraitement est appliqué automatiquement. "
               "Dans les listes, « (manquant) » représente une valeur absente.")

    if st.button("🔮 Prédire", type="primary"):
        values = {f["name"]: store[f["name"]] for f in schema}
        try:
            predicted, probabilities = prediction.predict(result, values)
        except Exception as error:
            st.session_state.pop("_pred_single_last", None)
            st.error(f"Prédiction impossible : {error}")
        else:
            st.session_state._pred_single_last = (st.session_state.signature, key, id(result), dict(values), predicted, probabilities)

    last = st.session_state.get("_pred_single_last")
    if last and last[0] == st.session_state.signature and last[1] == key and last[2] == id(result):
        current = {f["name"]: store[f["name"]] for f in schema}
        if last[3] == current:
            _, _, _, _, predicted, probabilities = last
            text = f"{predicted:.4f}" if probabilities is None else str(predicted)
            st.success(f"Prédiction de **{result['target']}** : **{text}**")
            if probabilities is not None:
                st.bar_chart(probabilities, x="Classe", y="Probabilité")
                st.dataframe(probabilities, hide_index=True, width="stretch")
        else:
            st.caption("Valeurs modifiées : cliquez sur « 🔮 Prédire » pour actualiser.")

    visible = schema
    if len(schema) > _WIDE_THRESHOLD:
        left_f, right_f = st.columns([3, 1], vertical_alignment="bottom")
        query = left_f.text_input(
            "🔎 Filtrer les variables affichées",
            key=f"obs_filter_{version}",
            placeholder="Nom de variable…",
        )
        show_all = right_f.toggle(
            "Tout afficher",
            value=False,
            key=f"obs_show_all_{version}",
        )
        needle = query.strip().lower()
        matched = [f for f in schema if needle in f["name"].lower()] if needle else schema
        if not show_all and len(matched) > _WIDE_THRESHOLD:
            visible = matched[:_WIDE_THRESHOLD]
            st.caption(
                f"Affichage des {_WIDE_THRESHOLD} premières variables sur {len(matched)} "
                f"({len(schema)} au total). Les variables masquées conservent leurs valeurs."
            )
        else:
            visible = matched
            if needle:
                st.caption(f"{len(visible)} variable(s) correspondante(s) sur {len(schema)}.")

    if not visible:
        st.info("Aucune variable ne correspond au filtre.")
    else:
        columns = st.columns(3)
        for i, field in enumerate(visible):
            name = field["name"]
            widget_key = f"obs_{version}_{name}"
            if widget_key not in st.session_state:
                st.session_state[widget_key] = store[name]
            with columns[i % 3]:
                if field["kind"] == "number":
                    kwargs = {"step": 1.0} if field.get("is_int") else {}
                    store[name] = st.number_input(
                        name, help=field["help"], format="%g", key=widget_key,
                        on_change=_sync_field, args=(name, widget_key), **kwargs,
                    )
                elif field["kind"] == "choice":
                    options = [*field["options"], None]
                    store[name] = st.selectbox(
                        name, options, key=widget_key,
                        format_func=lambda v: "(manquant)" if v is None else str(v),
                        on_change=_sync_field, args=(name, widget_key),
                    )
                else:
                    store[name] = st.text_input(
                        name, key=widget_key, on_change=_sync_field, args=(name, widget_key),
                    )

with tab_batch:
    st.caption("Importez un fichier contenant les variables explicatives attendues par le modèle.")
    batch_file = st.file_uploader(
        "Fichier à prédire (CSV, Excel, ARFF, JSON, Parquet…)",
        key=f"batch_file_{version}",
    )
    if batch_file is not None:
        content = batch_file.getvalue()
        cache_id = (st.session_state.signature, key, id(result), batch_file.name, hashlib.sha1(content).digest())
        cached = st.session_state.get("_pred_batch_cache")
        if cached and cached[0] == cache_id:
            pred_df, csv_data = cached[1], cached[2]
        else:
            try:
                with st.spinner("Chargement et prédiction en cours…"):
                    batch_df, _ = dl.load_dataset(batch_file.name, content)
                    pred_df = prediction.predict_batch(result, batch_df)
                    csv_data = export.csv_bytes(pred_df)
            except Exception as error:
                st.error(f"Prédiction par lot impossible : {error}")
                pred_df = csv_data = None
            else:
                st.session_state._pred_batch_cache = (cache_id, pred_df, csv_data)
        if pred_df is not None:
            st.success(f"{len(pred_df)} ligne(s) prédite(s).")
            if pred_df.shape[1] > 20:
                st.caption("Les colonnes « Prédiction » et « P(…) » sont ajoutées en fin de tableau.")
            ui.table(pred_df, limit=200)
            st.download_button(
                "⬇️ Télécharger les prédictions (CSV)",
                csv_data,
                f"lot_predictions_{key}.csv",
                "text/csv",
                on_click="ignore",
            )

st.page_link("pages/8_export.py", label="Passer à l'export", icon=":material/arrow_forward:")
