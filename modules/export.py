"""Exports CSV, modèle (.pkl) et rapport PDF."""
import io
import os
from datetime import datetime
from xml.sax.saxutils import escape

import joblib
import matplotlib
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Image, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from modules import comparison, evaluation
from modules.algorithms.base import CLASSIFICATION


def csv_bytes(df):
    return df.to_csv(index=False).encode("utf-8-sig")


def test_predictions(result):
    idx = result["y_test"].index
    line_num = (idx + 1) if pd.api.types.is_integer_dtype(idx) else np.arange(1, len(idx) + 1)
    table = pd.DataFrame({"Ligne": line_num, "Réel": result["y_test"].values,
                          "Prédit": result["y_pred"]})
    if result["proba"] is not None:
        for i, label in enumerate(result["classes"]):
            table[f"P({label})"] = result["proba"][:, i]
    return table


def model_bytes(result):
    keys = ("pipeline", "key", "name", "task", "target", "features", "classes", "params", "metrics")
    buffer = io.BytesIO()
    joblib.dump({k: result[k] for k in keys}, buffer)
    return buffer.getvalue()


def _fonts():
    """DejaVu (fournie avec matplotlib) gère les accents et la plupart des symboles."""
    folder = os.path.join(matplotlib.get_data_path(), "fonts", "ttf")
    pdfmetrics.registerFont(TTFont("DejaVu", os.path.join(folder, "DejaVuSans.ttf")))
    pdfmetrics.registerFont(TTFont("DejaVu-Bold", os.path.join(folder, "DejaVuSans-Bold.ttf")))


def _figure_image(figure, width):
    buffer = io.BytesIO()
    figure.savefig(buffer, format="png", dpi=150, bbox_inches="tight")
    buffer.seek(0)
    w, h = figure.get_size_inches()
    return Image(buffer, width=width, height=width * h / w)


def _evaluation_plot(result):
    figure = Figure(figsize=(9, 3.8), layout="constrained")
    left, right = figure.subplots(1, 2)
    if result["task"] == CLASSIFICATION:
        classes = result["classes"]
        matrix = evaluation.confusion(result["y_test"], result["y_pred"], classes)
        left.imshow(matrix, cmap="Blues")
        left.set_title("Matrice de confusion")
        left.set_xlabel("Prédite")
        left.set_ylabel("Réelle")
        if len(classes) <= 15:
            names = [str(c)[:12] for c in classes]
            left.set_xticks(range(len(classes)), names, rotation=45, ha="right")
            left.set_yticks(range(len(classes)), names)
            for (i, j), value in np.ndenumerate(matrix):
                left.text(j, i, value, ha="center", va="center",
                          color="white" if value > matrix.max() / 2 else "black")
        curves = evaluation.roc_curves(result["y_test"], result["proba"], classes, result["positive"])
        for curve in curves[:10]:
            right.plot(curve["fpr"], curve["tpr"], label=f"{str(curve['classe'])[:12]} ({curve['auc']:.3f})")
        right.plot([0, 1], [0, 1], "k--", linewidth=0.8)
        right.set_title("Courbe ROC (AUC)")
        right.set_xlabel("Faux positifs")
        right.set_ylabel("Vrais positifs")
        if curves:
            right.legend(fontsize=7)
    else:
        real, predicted = result["y_test"].to_numpy(), result["y_pred"]
        left.scatter(real, predicted, s=8)
        left.plot([real.min(), real.max()], [real.min(), real.max()], "k--", linewidth=0.8)
        left.set_title("Prédit vs réel")
        right.hist(real - predicted, bins=30)
        right.set_title("Résidus")
    return figure


def pdf_report(info, steps_log, results):
    _fonts()
    styles = getSampleStyleSheet()
    for style in styles.byName.values():
        if hasattr(style, "fontName"):
            style.fontName = "DejaVu-Bold" if style.name.startswith(("Heading", "Title")) else "DejaVu"
    width = A4[0] - 3 * cm

    def text(content, style="BodyText"):
        return Paragraph(escape(str(content)), styles[style])

    def table(df):
        cell = styles["BodyText"].clone("cell", fontSize=7, leading=9)
        head = styles["BodyText"].clone("head", fontSize=7, leading=9, fontName="DejaVu-Bold")

        def format_cell(v):
            if pd.isna(v):
                return "—"
            if isinstance(v, (float, np.floating)):
                return f"{v:.4f}"
            return str(v)

        rows = [[Paragraph(escape(str(c)), head) for c in df.columns]]
        for values in df.itertuples(index=False, name=None):
            rows.append([Paragraph(escape(format_cell(v)), cell) for v in values])
        n_cols = len(df.columns)
        if n_cols <= 1:
            widths = [width] * n_cols
        else:
            widths = [width * 0.2] + [width * 0.8 / (n_cols - 1)] * (n_cols - 1)
        output = Table(rows, colWidths=widths, repeatRows=1)
        output.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
                                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e0e7ff")),
                                    ("VALIGN", (0, 0), (-1, -1), "MIDDLE")]))
        return output

    story = [text("Rapport – Projet de fouille de données", "Title"),
             text(f"Généré le {datetime.now():%d/%m/%Y à %H:%M}"), text("1. Jeu de données", "Heading2")]
    story += [text(f"{key} : {value}") for key, value in info.items()]
    story.append(text("2. Prétraitement", "Heading2"))
    if steps_log.empty:
        story.append(text("Aucune opération appliquée."))
    else:
        story.append(table(steps_log))
    if results:
        summary = comparison.table(results)
        metrics = comparison.metric_names(results)
        story += [text("3. Comparaison des algorithmes", "Heading2"),
                  table(summary[["Algorithme", *metrics]]), Spacer(1, 6),
                  table(summary.drop(columns=metrics))]
        main = "F1-score" if "F1-score" in metrics else "RMSE"
        story.append(text(f"Meilleur algorithme selon {main} : {', '.join(comparison.best(summary, main))}"))
        story.append(text("4. Détails par algorithme", "Heading2"))
        for result in results.values():
            parameters = ", ".join(f"{k}={v}" for k, v in result["params"].items())
            story += [text(result["name"], "Heading3"),
                      text(f"Cible : {result['target']} · apprentissage : {result['n_train']} lignes · "
                           f"test : {result['n_test']} lignes · CV : {result['folds']} plis"),
                      text(f"Paramètres : {parameters}"),
                      text("Validation croisée sur le jeu d'apprentissage :"), Spacer(1, 6),
                      table(result["cv"]), Spacer(1, 6),
                      _figure_image(_evaluation_plot(result), width)]
    buffer = io.BytesIO()
    SimpleDocTemplate(buffer, pagesize=A4, leftMargin=1.5 * cm, rightMargin=1.5 * cm).build(story)
    return buffer.getvalue()
