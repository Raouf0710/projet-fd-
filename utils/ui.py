"""Composants d'affichage réutilisés par les pages."""
import pandas as pd
import streamlit as st

from modules import preprocessing as pp


def show_messages():
    # Les succès et infos passent en toast pour éviter les sauts de page ; erreurs et alertes restent visibles.
    box = st.container()
    for kind, message in st.session_state.flash:
        if kind in ("success", "info"):
            st.toast(message, icon="✅" if kind == "success" else "ℹ️")
        else:
            getattr(box, kind)(message)
    st.session_state.flash = []


def printable(df):
    """Convertit les colonnes de types mélangés en texte pour un affichage sans erreur."""
    df = df.copy()
    for column in df.columns:
        if df[column].dtype == object:
            df[column] = pp.as_text(df[column])
    return df


def table(df, limit=1000, **options):
    if len(df) > limit:
        st.caption(f"Aperçu des {limit} premières lignes sur {len(df):,}.".replace(",", " "))
    st.dataframe(printable(df.head(limit)), width="stretch", **options)


def shape_metrics(df):
    columns = st.columns(4)
    columns[0].metric("Lignes", f"{len(df):,}".replace(",", " "))
    columns[1].metric("Colonnes", df.shape[1])
    columns[2].metric("Valeurs manquantes", f"{int(df.isna().sum().sum()):,}".replace(",", " "))
    columns[3].metric("Doublons", int(df.duplicated().sum()))


def param_widgets(params, prefix, disabled=False, defaults=None):
    """Génère un widget par paramètre et retourne {nom: valeur}."""
    values = {}
    if not params:
        return values
    columns = st.columns(min(len(params), 3))
    for i, p in enumerate(params):
        key = f"{prefix}_{p.name}"
        st.session_state.setdefault(key, (defaults or {}).get(p.name, p.default))
        common = dict(label=p.label, key=key, help=p.help, disabled=disabled,
                      persist_state="session" if prefix.startswith("w_") else None)
        with columns[i % len(columns)]:
            if p.kind == "choice":
                values[p.name] = st.selectbox(options=p.options, **common)
            elif p.kind == "bool":
                values[p.name] = st.checkbox(**common)
            elif p.kind == "text":
                values[p.name] = st.text_input(**common)
            else:
                cast = int if p.kind == "int" else float
                step = p.step if p.step is not None else (1 if p.kind == "int" else 0.01)
                fmt = p.fmt if p.fmt is not None else ("%d" if p.kind == "int" else "%.3f")
                values[p.name] = st.number_input(
                    min_value=cast(p.minimum), max_value=cast(p.maximum),
                    step=cast(step), format=fmt, **common)
    return values


def details(items):
    """Affiche les éléments propres à un algorithme."""
    for kind, title, content in items:
        st.markdown(f"#### {title}")
        if kind == "text":
            st.write(content)
        elif kind == "table":
            table(content, hide_index=True)
        elif kind == "code":
            st.code(content, language=None)
        elif kind == "graph":
            st.graphviz_chart(content, width="content")
        elif kind == "importance":
            top = content.head(20).iloc[::-1]
            st.bar_chart(pd.DataFrame(top), x="Variable", y="Importance", horizontal=True, sort=False)
        elif kind == "figure":
            st.plotly_chart(content)
