"""Tests de non-régression pour tous les cas limites détectés lors de l'audit QA complet."""
import numpy as np
import pandas as pd
import unittest
from streamlit.testing.v1 import AppTest

from modules import (
    comparison,
    data_analysis as da,
    data_loader as dl,
    evaluation,
    export,
    prediction,
    preprocessing as pp,
    training,
)
from modules.algorithms import registry
from modules.algorithms.base import CLASSIFICATION, REGRESSION


class AuditDataAndPreprocessingTests(unittest.TestCase):
    def test_extra_fields_on_first_row_do_not_shift_columns(self):
        arff = b"@relation t\n@attribute a string\n@attribute b numeric\n@data\nfoo, 1, EXTRA\nbar, 2\nbaz, 3\n"
        df_arff, _ = dl.load_dataset("extra.arff", arff)
        self.assertEqual(df_arff["a"].tolist(), ["foo", "bar", "baz"])
        self.assertEqual(df_arff["b"].tolist(), [1.0, 2.0, 3.0])

        df_csv, notes = dl.load_dataset("extra.csv", b"a,b\nfoo,1,EXTRA\nbar,2\nbaz,3\n")
        self.assertEqual(df_csv["a"].tolist(), ["foo", "bar", "baz"])
        self.assertEqual(df_csv["b"].tolist(), [1.0, 2.0, 3.0])
        self.assertTrue(any("excédentaires" in n for n in notes))

    def test_xml_latin1_autodetect_and_json_shapes_and_corrupt_files(self):
        xml = '<?xml version="1.0" encoding="latin-1"?><rows><row><nom>Café</nom><val>1</val></row></rows>'.encode("latin-1")
        df_xml, _ = dl.load_dataset("x.xml", xml)
        self.assertEqual(df_xml["nom"].tolist(), ["Café"])

        df_split, _ = dl.load_dataset("s.json", b'{"columns":["a","b"],"index":[0,1,2],"data":[[1,2],[3,4]]}')
        self.assertEqual(list(df_split.columns), ["a", "b"])
        self.assertEqual(df_split.shape, (2, 2))

        df_nested, _ = dl.load_dataset("n.json", b'{"user":{"name":"Alice","age":30},"meta":{"role":"admin"}}')
        self.assertIn("user.name", df_nested.columns)
        self.assertEqual(df_nested.shape, (1, 3))

        for name, content in [
            ("bad.zip", b"notazip"),
            ("bad.csv.gz", b"notagz"),
            ("bad.xml", b"<rows><unclosed>"),
            ("bad.sqlite", b"notasqlite"),
            ("bad.dta", b"notadta"),
        ]:
            with self.assertRaises(ValueError, msg=name):
                dl.load_dataset(name, content)

    def test_mixed_timezones_inf_decimal_scaling_and_onehot_clash(self):
        s_tz = pd.Series(
            ["2024-01-01T10:00:00+01:00", "2024-06-01T10:00:00+02:00", "2024-03-01T10:00:00Z"] * 5,
            name="dt",
        )
        self.assertEqual(da.column_type(s_tz)[0], da.DATE)

        df = pd.DataFrame({
            "dt": s_tz[:12].tolist() * 2,
            "x_inf": [1.0, 2.0, 3.0, np.inf, -np.inf, 4.0] * 4,
            "only_inf": [np.inf, -np.inf] * 12,
            "huge": [1.0, 1e308] * 12,
            "cat": ["A", "B", "C", "D"] * 6,
            "cat=A": [0, 1, 0, 1] * 6,
        })
        self.assertNotIn("only_inf", da.numeric_columns(df))
        steps = pp.auto_steps(df, target="cat=A", normalization="decimal_scaling")
        out, _ = pp.run_steps(df, steps)
        self.assertNotIn("only_inf", out.columns)
        self.assertFalse(out.isna().any().any())
        self.assertFalse(np.isinf(out.select_dtypes(include=np.number).to_numpy()).any())

        # log1p négatif doit échouer dans run_steps ET dans RecipeTransformer
        df_neg = pd.DataFrame({"v": [-5.0, 1.0, 2.0]})
        with self.assertRaises(ValueError):
            pp.RecipeTransformer([pp.make_step("log1p", "v")]).fit(df_neg)


class AuditAlgorithmsAndPipelineTests(unittest.TestCase):
    def test_naive_bayes_class_named_variable(self):
        rng = np.random.default_rng(1)
        df = pd.DataFrame({
            "x1": rng.normal(0, 1, 40),
            "x2": rng.normal(5, 2, 40),
            "target": ["Variable", "Other"] * 20,
        })
        cfg = training.Config(target="target", features=["x1", "x2"], task=CLASSIFICATION, folds=3, seed=42)
        prep = training.prepare(df, df, [], cfg)
        res = training.train(registry()["naive_bayes"], {"variant": "Gaussien", "alpha": 1.0, "var_smoothing": 1e-5}, prep, cfg)
        self.assertEqual(res["target"], "target")
        self.assertTrue(len(res["details"]) >= 3)

    def test_natural_sort_tie_consistency_between_proba_and_y_pred(self):
        df = pd.DataFrame({
            "x": [0.0, 0.0, 1.0, 1.0] * 20,
            "y": ["1", "1", "2", "10"] * 20,
        })
        cfg = training.Config(target="y", features=["x"], task=CLASSIFICATION, test_size=0.25, folds=3, seed=42)
        prep = training.prepare(df, df, [], cfg)
        self.assertEqual(prep.classes, ["1", "2", "10"])
        for algo_key in ("cart", "c45", "knn", "naive_bayes", "regression", "mlp"):
            alg = registry()[algo_key]
            params = {p.name: p.default for p in alg.params(CLASSIFICATION)}
            if alg.needs_k:
                params["n_neighbors"] = 3
            res = training.train(alg, params, prep, cfg)
            argmax_preds = np.asarray([res["classes"][i] for i in np.argmax(res["proba"], axis=1)], dtype=object)
            self.assertTrue(np.array_equal(argmax_preds, res["y_pred"]), algo_key)
            batch_out = prediction.predict_batch(res, prep.X_test)
            self.assertTrue(np.array_equal(batch_out["Prédiction"].to_numpy(), res["y_pred"]), algo_key)
            p_one, p_df = prediction.predict(res, {"x": 1.0})
            self.assertEqual(p_df["Classe"].tolist(), ["1", "2", "10"], algo_key)
            self.assertEqual(p_one, p_df.loc[p_df["Probabilité"].idxmax(), "Classe"], algo_key)

    def test_ols_collinear_and_exact_fit_mask_inference(self):
        rng = np.random.default_rng(7)
        x1 = rng.normal(0, 1, 50)
        z = rng.normal(0, 1, 50)
        df = pd.DataFrame({
            "x1": x1,
            "x2": 2.0 * x1,
            "z": z,
            "y": 3.0 * x1 + 4.0 * z + rng.normal(0, 0.2, 50),
        })
        cfg = training.Config(target="y", features=["x1", "x2", "z"], task=REGRESSION, test_size=0.2, folds=3, seed=0)
        prep = training.prepare(df, df, [], cfg)
        mr = registry()["multiple_regression"]
        res = training.train(mr, {"method": "Moindres carrés (OLS)", "alpha": 1.0, "scale": True}, prep, cfg)
        tbl = res["details"][2][2].set_index("Variable")
        self.assertTrue(pd.isna(tbl.loc["x1", "Statistique t"]))
        self.assertTrue(pd.isna(tbl.loc["x2", "Statistique t"]))
        self.assertTrue(np.isfinite(tbl.loc["z", "Statistique t"]))
        self.assertLess(float(tbl.loc["z", "p-valeur"]), 1e-10)

        # Ajustement exact sans bruit : pas de statistique t gigantesque due au bruit flottant
        df_exact = pd.DataFrame({"x": np.linspace(0, 10, 20), "y": 3.0 * np.linspace(0, 10, 20) + 5.0})
        cfg_e = training.Config(target="y", features=["x"], task=REGRESSION, test_size=0.2, folds=3, seed=0)
        prep_e = training.prepare(df_exact, df_exact, [], cfg_e)
        res_e = training.train(mr, {"method": "Moindres carrés (OLS)", "alpha": 1.0, "scale": True}, prep_e, cfg_e)
        tbl_e = res_e["details"][2][2].set_index("Variable")
        self.assertTrue(pd.isna(tbl_e.loc["x", "Statistique t"]))

    def test_comparison_precision_prediction_na_export_index_and_eval_positive(self):
        comp_df = pd.DataFrame({"Algorithme": ["A", "B"], "MSE": [100000.0, 100000.9]})
        self.assertEqual(comparison.best(comp_df, "MSE"), ["A"])

        m = evaluation.metrics(
            CLASSIFICATION,
            np.array(["0", "1", "0", "1"]),
            np.array(["0", "1", "0", "1"]),
            proba=np.array([[0.9, 0.1], [0.1, 0.9], [0.8, 0.2], [0.2, 0.8]]),
            classes=["0", "1"],
            positive=None,
        )
        self.assertEqual(m["Accuracy"], 1.0)

        # Config non mutée par prepare(), prédiction pd.NA, et index texte dans export.test_predictions
        df = pd.DataFrame({"x": np.linspace(0, 10, 30), "y": ["A"] * 15 + ["B"] * 15})
        cfg = training.Config(target="y", features=["x"], task=CLASSIFICATION, test_size=0.2, folds=3, seed=0, positive=None)
        sig_before = cfg.signature("v1")
        prep = training.prepare(df, df, [], cfg)
        self.assertEqual(cfg.signature("v1"), sig_before)
        res = training.train(registry()["regression"], {"C": 1.0, "max_iter": 200, "scale": True}, prep, cfg)
        pred_na, _ = prediction.predict(res, {"x": pd.NA})
        self.assertIn(pred_na, ["A", "B"])

        res_str_idx = dict(res, y_test=pd.Series(res["y_test"].values, index=[f"row_{i}" for i in range(len(res["y_test"]))]))
        tp = export.test_predictions(res_str_idx)
        self.assertEqual(len(tp), len(res["y_test"]))

    def test_mlp_constant_target_and_wide_modelisation_expander(self):
        df_c = pd.DataFrame({"x1": np.linspace(0, 5, 30), "x2": np.linspace(5, 0, 30), "y": np.full(30, 42.0)})
        cfg_c = training.Config(target="y", features=["x1", "x2"], task=REGRESSION, folds=3, seed=0)
        prep_c = training.prepare(df_c, df_c, [], cfg_c)
        mlp = registry()["mlp"]
        res_c = training.train(mlp, {p.name: p.default for p in mlp.params(REGRESSION)}, prep_c, cfg_c)
        self.assertAlmostEqual(res_c["metrics"]["MAE"], 0.0)
        self.assertAlmostEqual(res_c["metrics"]["R²"], 1.0)

        # Vérifie que >30 variables explicatives se plient proprement dans 4_modelisation.py sans erreur
        wide = pd.DataFrame({f"c{i}": np.arange(20, dtype=float) for i in range(35)})
        wide["y"] = ["0", "1"] * 10
        at = AppTest.from_file(r"C:\Users\nazim\Desktop\Projet FD\app.py", default_timeout=60).run()
        at.session_state["raw"] = wide
        at.session_state["data"] = wide
        at.session_state["name"] = "wide.csv"
        at.session_state["notes"] = []
        at.session_state["version"] = "vw"
        at.switch_page("pages/4_modelisation.py").run()
        self.assertEqual(list(at.exception), [])
        self.assertEqual(at.session_state["w_seed"], 20)
        self.assertEqual(training.Config(target="y", features=["c0"], task=CLASSIFICATION).seed, 20)
        self.assertTrue(any("Variables explicatives (35 / 35" in e.label for e in at.expander))


if __name__ == "__main__":
    unittest.main()
