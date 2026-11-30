"""Tests unitaires et d'intégration pour Projet FD."""
import io
import os
import sqlite3
import tempfile
import unittest
import zipfile

import joblib
import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

from modules import (
    comparison,
    data_analysis as da,
    data_loader as dl,
    elbow,
    evaluation,
    export,
    prediction,
    preprocessing as pp,
    training,
)
from modules.algorithms import registry
from modules.algorithms.c45 import C45Classifier
from modules.algorithms.naive_bayes import GAUSSIAN, MULTINOMIAL, NaiveBayesClassifier
from utils import state


class DataLoaderTests(unittest.TestCase):
    def test_arff_double_quotes_with_apostrophe_and_comma(self):
        arff = (
            b"@relation people\n"
            b"@attribute name string\n"
            b"@attribute note\n"
            b"@attribute tag{A,B}\n"
            b"@attribute score numeric\n"
            b"@data\n"
            b'"O\'Brien, Jr.", "ok", A, 10\n'
            b'"foo, \'bar\', baz", "fine", B, 20.5\n'
            b'"bad", "row", A, 1, extra\n'
        )
        df, _ = dl.load_dataset("people.arff", arff)
        self.assertEqual(df.shape, (2, 4))
        self.assertEqual(df["name"].tolist(), ["O'Brien, Jr.", "foo, 'bar', baz"])
        self.assertEqual(df["score"].tolist(), [10.0, 20.5])

    def test_arff_single_quotes(self):
        arff = (
            b"@relation test\n@attribute s string\n@attribute v numeric\n@data\n"
            b"'O''Brien, Jr.', 1\n'say \"hi\", bob', 2\n"
        )
        df, _ = dl.load_dataset("sq.arff", arff)
        self.assertEqual(df["s"].tolist(), ["O'Brien, Jr.", 'say "hi", bob'])

    def test_single_line_decimal_comma_csv(self):
        df, _ = dl.load_dataset("one.csv", b"12,5;34,2\n")
        self.assertEqual(df.shape, (1, 2))
        self.assertAlmostEqual(float(df.iloc[0, 0]), 12.5)
        self.assertAlmostEqual(float(df.iloc[0, 1]), 34.2)

    def test_empty_sqlite_raises_value_error(self):
        h, path = tempfile.mkstemp(suffix=".db")
        os.close(h)
        try:
            sqlite3.connect(path).close()
            with open(path, "rb") as f:
                data = f.read()
            with self.assertRaises(ValueError):
                dl.load_dataset("empty.db", data)
        finally:
            os.remove(path)

    def test_xml_latin1_encoding(self):
        xml = '<?xml version="1.0" encoding="latin-1"?><rows><row><nom>Café</nom><val>1</val></row></rows>'.encode("latin-1")
        df, _ = dl.load_dataset("data.xml", xml, encoding="latin-1")
        self.assertEqual(df["nom"].tolist(), ["Café"])


class DataAnalysisTests(unittest.TestCase):
    def test_id_detection_case_variations(self):
        vals = np.arange(0, 60, 2)
        for name in ("ID_client", "Id_user", "userId", "userID", "Unnamed: 0", "row_index"):
            kind, _ = da.column_type(pd.Series(vals, name=name))
            self.assertEqual(kind, da.ID, f"{name} should be ID")
        for name in ("valid", "fluid"):
            kind, _ = da.column_type(pd.Series(vals, name=name))
            self.assertEqual(kind, da.NUM_DISC, f"{name} should not be ID")


class PreprocessingTests(unittest.TestCase):
    def test_auto_steps_normalizes_non_unit_binary_numeric(self):
        df = pd.DataFrame({
            "unit_bin": [0, 1] * 10,
            "scaled_bin": [0, 216] * 10,
            "cont": np.linspace(0, 10, 20),
            "target": ["a", "b"] * 10,
        })
        steps = pp.auto_steps(df, target="target", normalization="minmax")
        prep, _ = pp.run_steps(df, steps)
        self.assertEqual(set(prep["unit_bin"]), {0, 1})
        self.assertAlmostEqual(float(prep["scaled_bin"].min()), 0.0)
        self.assertAlmostEqual(float(prep["scaled_bin"].max()), 1.0)

    def test_datetime_parts_collision_in_auto_steps(self):
        df = pd.DataFrame({
            "date": pd.date_range("2024-01-01", periods=15),
            "date_annee": np.arange(15),
            "y": ["0", "1"] * 7 + ["0"],
        })
        steps = pp.auto_steps(df, target="y")
        prep, _ = pp.run_steps(df, steps)
        self.assertIn("date_annee", prep.columns)
        self.assertTrue(any(c.startswith("date_dt") for c in prep.columns))

    def test_bin_codes_and_smoothing_boundaries(self):
        s = pd.Series([1.0, 1.0, 1.0, 1.0, 5.0, 5.0, 10.0], name="v")
        step = pp.make_step("smoothing", "v", method="Moyenne", bins=4)
        out, _ = pp.apply_step(s.to_frame(), step)
        # 5.0 tombe dans [5.0, 10.0] (moyenne = (5+5+10)/3 = 6.6667), pas avec 1.0
        self.assertAlmostEqual(float(out["v"].iloc[4]), (5.0 + 5.0 + 10.0) / 3.0)
        self.assertAlmostEqual(float(out["v"].iloc[0]), 1.0)

    def test_recipe_transformer_matches_run_steps_and_handles_empty_fold(self):
        df = pd.DataFrame({
            "x": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            "c": ["a", "b", "a", "b", "c", "a"],
            "drop_me": [1, 1, 1, 1, 1, 1],
        })
        steps = [
            pp.make_step("drop_column", "drop_me"),
            pp.make_step("minmax", "x"),
            pp.make_step("onehot", "c"),
        ]
        out_run, _ = pp.run_steps(df, steps)
        rt = pp.RecipeTransformer(steps)
        out_rt = rt.fit_transform(df)
        pd.testing.assert_frame_equal(out_run, out_rt)

        # Colonne entièrement NaN dans un pli : onehot est ignoré sans supprimer la colonne
        df_nan = pd.DataFrame({"x": [1.0, 2.0], "c": [np.nan, np.nan]})
        rt_nan = pp.RecipeTransformer([pp.make_step("onehot", "c")]).fit(df_nan)
        self.assertIn("c", rt_nan.transform(df_nan).columns)

    def test_row_mask_not_equal_on_mixed_column(self):
        df = pd.DataFrame({"m": ["1", "2", "abc", np.nan]})
        step = pp.make_step("drop_rows_value", "m", condition="!=", value="1")
        out, _ = pp.apply_step(df, step)
        self.assertEqual(out["m"].iloc[0], "1")
        self.assertTrue(pd.isna(out["m"].iloc[1]))
        self.assertEqual(len(out), 2)


class ModelingAndAlgorithmsTests(unittest.TestCase):
    def test_c45_consistency_with_missing_and_categoricals(self):
        rng = np.random.default_rng(12)
        X = pd.DataFrame({
            "num": np.where(rng.random(120) < 0.15, np.nan, rng.normal(0, 2, 120)),
            "cat": rng.choice(["A", "B", "C", None], 120),
        })
        y = np.where((X["num"].fillna(0) > 0) | (X["cat"] == "A"), "oui", "non")
        clf = C45Classifier(max_depth=6, min_samples_leaf=2, prune=True).fit(X, y)
        proba = clf.predict_proba(X)
        self.assertEqual(proba.shape, (120, 2))
        self.assertFalse(np.isnan(proba).any())
        self.assertTrue(np.allclose(proba.sum(axis=1), 1.0))

    def test_naive_bayes_auto_choice(self):
        rng = np.random.default_rng(0)
        X_tab = pd.DataFrame({"age": rng.integers(20, 70, 60), "salaire": rng.integers(1500, 6000, 60)})
        y = np.where(X_tab["age"] > 45, "1", "0")
        nb_tab = NaiveBayesClassifier().fit(X_tab, y)
        self.assertEqual(nb_tab.variant_, GAUSSIAN)

        X_sparse = pd.DataFrame(rng.choice([0, 0, 0, 1, 2], size=(60, 10)), columns=[f"w{i}" for i in range(10)])
        nb_sparse = NaiveBayesClassifier().fit(X_sparse, y)
        self.assertEqual(nb_sparse.variant_, MULTINOMIAL)

    def test_singleton_minority_class_cv_safe(self):
        df = pd.DataFrame({"x": np.arange(20, dtype=float), "y": ["A"] * 19 + ["B"]})
        cfg = training.Config(target="y", features=["x"], task="classification", test_size=0.2, stratify=True, folds=5, seed=1)
        prep = training.prepare(df, df, [], cfg)
        self.assertEqual(int((prep.y_train == "B").sum()), 1)
        res = training.train(registry()["regression"], {"C": 1.0, "max_iter": 200, "scale": True}, prep, cfg)
        self.assertGreaterEqual(res["folds"], 4)

    def test_elbow_point_avoids_false_k1_on_bump(self):
        self.assertEqual(elbow.elbow_point(np.array([0.10, 0.12, 0.08])), 3)
        self.assertEqual(elbow.elbow_point(np.array([0.30, 0.12, 0.10, 0.095, 0.094])), 2)

    def test_report_table_and_pdf_export_edge_cases(self):
        rt = evaluation.report_table(["accuracy", "macro avg"], ["accuracy", "macro avg"], ["accuracy", "macro avg"])
        self.assertEqual(len(rt), 2)
        pdf = export.pdf_report(
            {"Fichier": "test.csv"},
            pd.DataFrame({"Colonne": ["a"]}),
            {},
        )
        self.assertTrue(pdf.startswith(b"%PDF"))

    def test_prediction_schema_numeric_stored_as_text(self):
        df = pd.DataFrame({"prix": ["10", "20", "30", "40"], "y": ["0", "1", "0", "1"]})
        schema = prediction.input_schema(df, ["prix"])
        self.assertEqual(schema[0]["kind"], "number")
        self.assertAlmostEqual(schema[0]["default"], 25.0)


class StreamlitAppTests(unittest.TestCase):
    def test_multipage_navigation_and_discretized_target(self):
        df = pd.DataFrame({
            "x1": np.linspace(0, 10, 40),
            "x2": np.linspace(10, 0, 40),
            "y": np.linspace(0, 100, 40),
        })
        steps = [pp.make_step("discretize", "y", method="Amplitudes égales", bins=3)]
        prep, log = pp.run_steps(df, steps)

        at = AppTest.from_file(r"C:\Users\nazim\Desktop\Projet FD\app.py", default_timeout=60)
        at.run()
        at.session_state["raw"] = df
        at.session_state["data"] = prep
        at.session_state["name"] = "synth.csv"
        at.session_state["notes"] = []
        at.session_state["version"] = "testv1"
        at.session_state["steps"] = steps
        at.session_state["log"] = [state._entry(s, m) for s, m in zip(steps, log)]

        for page in ("pages/0_accueil.py", "pages/1_import.py", "pages/2_analyse.py", "pages/3_pretraitement.py", "pages/8_export.py"):
            at.switch_page(page)
            at.run()
            self.assertEqual(list(at.exception), [], f"Exceptions on {page}: {at.exception}")

        at.switch_page("pages/4_modelisation.py")
        at.run()
        self.assertEqual(list(at.exception), [])
        self.assertEqual(at.session_state["w_task_y"], "classification")


if __name__ == "__main__":
    unittest.main()
