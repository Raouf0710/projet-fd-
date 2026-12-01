"""Tests unitaires et d'intégration UI pour l'algorithme Réseau de neurones (MLP)."""
import io
import unittest
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.datasets import load_diabetes, make_classification
from streamlit.testing.v1 import AppTest

from modules import export, prediction, training
from modules.algorithms import registry
from modules.algorithms.base import CLASSIFICATION, REGRESSION


class MLPTests(unittest.TestCase):
    def test_registry_and_both_tasks(self):
        reg = registry()
        self.assertIn("mlp", reg)
        mlp = reg["mlp"]
        self.assertEqual(mlp.tasks, (CLASSIFICATION, REGRESSION))
        self.assertIn("MLP", mlp.name)

    def test_classification_and_details_curves(self):
        X, y = make_classification(
            n_samples=450, n_features=10, n_informative=8, n_redundant=2, n_classes=3, random_state=42
        )
        df = pd.DataFrame(X, columns=[f"x{i}" for i in range(10)])
        df["groupe"] = np.where(df["x0"] > 0, "haut", "bas")
        df["cible"] = [f"C{c}" for c in y]
        features = [f"x{i}" for i in range(10)] + ["groupe"]

        cfg = training.Config(target="cible", features=features, task=CLASSIFICATION, folds=3, seed=42)
        prep = training.prepare(df, df, [], cfg)
        mlp = registry()["mlp"]
        params = {p.name: p.default for p in mlp.params(CLASSIFICATION)}
        params["batch_size"] = 64

        res = training.train(mlp, params, prep, cfg)
        self.assertGreater(res["metrics"]["Accuracy"], 0.70)
        self.assertIsNotNone(res["proba"])
        detail_kinds = [d[0] for d in res["details"]]
        self.assertEqual(detail_kinds, ["text", "figure", "importance", "table"])

        # Vérifie que PKL, PDF et prédiction fonctionnent sans erreur
        pkl = export.model_bytes(res)
        loaded = joblib.load(io.BytesIO(pkl))
        self.assertTrue(np.array_equal(loaded["pipeline"].predict(prep.X_test), res["y_pred"]))
        batch_out = prediction.predict_batch(res, prep.X_test.head(20))
        self.assertTrue(np.array_equal(batch_out["Prédiction"].to_numpy(), res["y_pred"][:20]))
        pdf = export.pdf_report({"Fichier": "synth.csv"}, pd.DataFrame(), {"mlp": res})
        self.assertTrue(pdf.startswith(b"%PDF"))

    def test_regression_and_target_scaling_invariance(self):
        bunch = load_diabetes(as_frame=True)
        df = bunch.frame.copy()
        features = list(bunch.feature_names)
        mlp = registry()["mlp"]
        params = {p.name: p.default for p in mlp.params(REGRESSION)}

        cfg = training.Config(target="target", features=features, task=REGRESSION, folds=3, seed=42)
        prep = training.prepare(df, df, [], cfg)
        res = training.train(mlp, params, prep, cfg)
        self.assertGreater(res["metrics"]["R²"], 0.35)

        # Cible à grande échelle (ex. salaires / prix) : doit rester identique en R² grâce à la normalisation interne
        df_scaled_y = df.copy()
        df_scaled_y["target"] = df_scaled_y["target"] * 500.0 + 50000.0
        prep_big = training.prepare(df_scaled_y, df_scaled_y, [], cfg)
        res_big = training.train(mlp, params, prep_big, cfg)
        self.assertAlmostEqual(res["metrics"]["R²"], res_big["metrics"]["R²"], places=4)

    def test_small_dataset_and_lbfgs_edge_cases(self):
        mlp = registry()["mlp"]
        # 12 lignes / 3 classes : l'early stopping doit se désactiver proprement sans planter
        df_tiny = pd.DataFrame({
            "x1": np.arange(12, dtype=float),
            "x2": np.sin(np.arange(12, dtype=float)),
            "y": ["A"] * 4 + ["B"] * 4 + ["C"] * 4,
        })
        cfg_clf = training.Config(target="y", features=["x1", "x2"], task=CLASSIFICATION, test_size=0.25, folds=3, seed=0)
        prep_clf = training.prepare(df_tiny, df_tiny, [], cfg_clf)
        params_clf = {p.name: p.default for p in mlp.params(CLASSIFICATION)}
        res_tiny = training.train(mlp, params_clf, prep_clf, cfg_clf)
        self.assertEqual(res_tiny["folds"], 3)
        self.assertIn("Arrêt anticipé ignoré", res_tiny["details"][0][2])

        # Solveur L-BFGS : pas de loss_curve_, ne doit pas crasher dans details()
        bunch = load_diabetes(as_frame=True)
        df = bunch.frame.head(120).copy()
        features = list(bunch.feature_names)
        cfg_reg = training.Config(target="target", features=features, task=REGRESSION, folds=3, seed=42)
        prep_reg = training.prepare(df, df, [], cfg_reg)
        params_lbfgs = {
            **{p.name: p.default for p in mlp.params(REGRESSION)},
            "architecture": "Très petit (32)",
            "solver": "L-BFGS (quasi-Newton)",
            "alpha": 5.0,
            "max_iter": 400,
        }
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res_lbfgs = training.train(mlp, params_lbfgs, prep_reg, cfg_reg)
        self.assertEqual([d[0] for d in res_lbfgs["details"]], ["text", "importance", "table"])

    def test_streamlit_ui_renders_mlp_results_and_params(self):
        X, y = make_classification(n_samples=120, n_features=6, n_classes=2, random_state=42)
        df = pd.DataFrame(X, columns=[f"f{i}" for i in range(6)])
        df["y"] = np.where(y == 1, "oui", "non")
        features = [f"f{i}" for i in range(6)]
        cfg = training.Config(target="y", features=features, task=CLASSIFICATION, folds=3, seed=42)
        prep = training.prepare(df, df, [], cfg)
        mlp = registry()["mlp"]
        res = training.train(mlp, {p.name: p.default for p in mlp.params(CLASSIFICATION)}, prep, cfg)

        at = AppTest.from_file(r"C:\Users\nazim\Desktop\Projet FD\app.py", default_timeout=60)
        at.run()
        at.session_state["raw"] = df
        at.session_state["data"] = df
        at.session_state["name"] = "mlp.csv"
        at.session_state["notes"] = []
        at.session_state["version"] = "vm"

        # Page 4 : sélection de MLP et vérification des widgets flottants précis (alpha=0.0001, lr=0.001)
        at.switch_page("pages/4_modelisation.py")
        at.run()
        at.selectbox(key="w_algo").select("mlp").run()
        self.assertEqual(list(at.exception), [])
        float_vals = [w.value for w in at.number_input]
        self.assertIn(0.0001, float_vals)
        self.assertIn(0.001, float_vals)

        # Pages 5 à 8 avec résultat MLP en session
        at.session_state["results"] = {"mlp": res}
        at.session_state["signature"] = cfg.signature("vm")
        for page in ("pages/5_resultats.py", "pages/6_comparaison.py", "pages/7_prediction.py", "pages/8_export.py"):
            at.switch_page(page)
            at.run()
            self.assertEqual(list(at.exception), [], f"Exception on {page}: {at.exception}")


if __name__ == "__main__":
    unittest.main()
