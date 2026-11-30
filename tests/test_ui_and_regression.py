"""Tests automatisés pour la régression linéaire multiple et les corrections UI/UX."""
import io
import unittest
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd
from sklearn.datasets import load_diabetes
from streamlit.testing.v1 import AppTest

from modules import (
    comparison,
    data_loader as dl,
    export,
    prediction,
    preprocessing as pp,
    training,
)
from modules.algorithms import registry
from utils import state


class MultipleRegressionTests(unittest.TestCase):
    def test_registry_and_task_filtering(self):
        reg = registry()
        self.assertIn("multiple_regression", reg)
        mr = reg["multiple_regression"]
        self.assertEqual(mr.tasks, ("regression",))

    def test_ols_ridge_lasso_on_diabetes(self):
        bunch = load_diabetes(as_frame=True)
        df = bunch.frame
        features = list(bunch.feature_names)
        cfg = training.Config(target="target", features=features, task="regression", test_size=0.2, folds=5, seed=42)
        prep = training.prepare(df, df, [], cfg)
        alg = registry()["multiple_regression"]

        res_ols = training.train(alg, {"method": "Moindres carrés (OLS)", "alpha": 1.0, "scale": True}, prep, cfg)
        res_ridge = training.train(alg, {"method": "Ridge (L2)", "alpha": 10.0, "scale": True}, prep, cfg)
        res_lasso = training.train(alg, {"method": "Lasso (L1)", "alpha": 15.0, "scale": True}, prep, cfg)

        self.assertGreater(res_ols["metrics"]["R²"], 0.4)
        self.assertGreater(res_ridge["metrics"]["R²"], 0.4)
        self.assertIn("Statistique t", res_ols["details"][2][2].columns)
        self.assertIn("p-valeur", res_ols["details"][2][2].columns)
        # Lasso doit annuler au moins un coefficient avec alpha=15
        lasso_coefs = res_lasso["pipeline"].named_steps["model"].coef_
        self.assertLess(int(np.sum(np.abs(lasso_coefs) > 1e-8)), len(features))

        # Export PKL + PDF + Prédiction
        pkl = export.model_bytes(res_ols)
        loaded = joblib.load(io.BytesIO(pkl))
        self.assertTrue(np.allclose(loaded["pipeline"].predict(prep.X_test), res_ols["y_pred"]))
        pdf = export.pdf_report({"Fichier": "diabetes"}, pd.DataFrame(), {"multiple_regression": res_ols})
        self.assertTrue(pdf.startswith(b"%PDF"))

    def test_multicollinear_constant_and_edge_cases(self):
        rng = np.random.default_rng(7)
        x1 = rng.normal(0, 1, 30)
        df = pd.DataFrame({
            "x1": x1,
            "x2": 2.0 * x1,
            "const": np.full(30, 5.0),
            "cat": rng.choice(["nord", "sud"], 30),
            "y": 3.0 * x1 + rng.normal(0, 0.1, 30),
        })
        cfg = training.Config(target="y", features=["x1", "x2", "const", "cat"], task="regression", test_size=0.2, folds=3, seed=0)
        prep = training.prepare(df, df, [], cfg)
        alg = registry()["multiple_regression"]
        res = training.train(alg, {"method": "Moindres carrés (OLS)", "alpha": 1.0, "scale": True}, prep, cfg)
        coef_table = res["details"][2][2].set_index("Variable")
        self.assertTrue(pd.isna(coef_table.loc["const", "Statistique t"]))
        self.assertGreater(res["metrics"]["R²"], 0.95)


class UIAndWorkflowTests(unittest.TestCase):
    def test_toast_and_upload_persistence(self):
        # Vérifie que ui.show_messages() envoie success/info en toast et warning/error en bannière
        toast_at = AppTest.from_string(
            "import sys; sys.path.insert(0, r'C:\\Users\\nazim\\Desktop\\Projet FD')\n"
            "from utils import state, ui\n"
            "state.init()\n"
            "ui.show_messages()\n"
        ).run()
        toast_at.session_state["flash"] = [("success", "OK toast"), ("warning", "Warn banner")]
        toast_at.run()
        self.assertEqual([(t.value, t.icon) for t in toast_at.toast], [("OK toast", "✅")])
        self.assertTrue(any("Warn banner" in w.value for w in toast_at.warning))
        self.assertEqual(toast_at.session_state["flash"], [])

        at = AppTest.from_file(r"C:\Users\nazim\Desktop\Projet FD\app.py", default_timeout=60)
        at.run()
        at.switch_page("pages/1_import.py")
        at.run()

        # Options d'import persistantes via last_upload
        at.session_state["last_upload"] = ("mini.csv", b"a,b\n1,2\n3,4\n")
        at.switch_page("pages/2_analyse.py")
        at.run()
        at.switch_page("pages/1_import.py")
        at.run()
        self.assertTrue(any("mini.csv" in c.value for c in at.caption))

    def test_analyse_correlations_skips_constants_and_empty_dist(self):
        df = pd.DataFrame({
            "c0": [0.0] * 20,
            "c1": [0.0] * 20,
            "x1": np.linspace(0, 10, 20),
            "x2": np.linspace(10, 0, 20),
            "vide": [np.nan] * 20,
        })
        at = AppTest.from_file(r"C:\Users\nazim\Desktop\Projet FD\app.py", default_timeout=60)
        at.run()
        at.session_state["raw"] = df
        at.session_state["data"] = df
        at.session_state["name"] = "corr.csv"
        at.session_state["notes"] = []
        at.session_state["version"] = "v_corr"
        at.switch_page("pages/2_analyse.py")
        at.session_state["analyse_tabs"] = "Corrélations"
        at.run()
        self.assertEqual(list(at.exception), [])
        at.session_state["analyse_tabs"] = "Distributions"
        at.run()
        at.selectbox[0].select("vide").run()
        self.assertTrue(any("Aucune valeur non manquante" in i.value for i in at.info))

    def test_target_sync_task_reset_and_feature_restore(self):
        df = pd.DataFrame({
            "x1": np.linspace(0, 10, 40),
            "x2": np.linspace(10, 0, 40),
            "y": np.linspace(0, 100, 40),
        })
        at = AppTest.from_file(r"C:\Users\nazim\Desktop\Projet FD\app.py", default_timeout=60)
        at.run()
        at.session_state["raw"] = df
        at.session_state["data"] = df
        at.session_state["name"] = "sync.csv"
        at.session_state["notes"] = []
        at.session_state["version"] = "v1"

        # Page 4 initialise w_task_y = regression
        at.switch_page("pages/4_modelisation.py")
        at.run()
        self.assertEqual(at.session_state["w_task_y"], "regression")

        # Retour page 3 : discrétisation de y + suppression de x1
        at.switch_page("pages/3_pretraitement.py")
        at.run()
        steps = [
            pp.make_step("discretize", "y", method="Amplitudes égales", bins=3),
            pp.make_step("drop_column", "x1"),
        ]
        d1, l1 = pp.run_steps(df, steps)
        at.session_state["data"] = d1
        at.session_state["steps"] = steps
        at.session_state["log"] = [state._entry(s, m) for s, m in zip(steps, l1)]
        at.session_state["version"] = "v2"

        # Retour page 4 : w_task_y doit basculer sur classification et x1 est retirée
        at.switch_page("pages/4_modelisation.py")
        at.run()
        self.assertEqual(at.session_state["w_task_y"], "classification")
        self.assertNotIn("x1", at.session_state["w_features_y"])

        # Annuler suppression x1 -> x1 doit revenir dans w_features_y
        at.session_state["data"] = df
        at.session_state["steps"] = []
        at.session_state["log"] = []
        at.session_state["version"] = "v3"
        at.switch_page("pages/4_modelisation.py")
        at.run()
        self.assertIn("x1", at.session_state["w_features_y"])

    def test_pages_5_to_8_links_batch_prediction_and_export_persistence(self):
        bunch = load_diabetes(as_frame=True)
        df = bunch.frame.head(80).copy()
        features = list(bunch.feature_names)
        cfg = training.Config(target="target", features=features, task="regression", folds=3, seed=0)
        prep = training.prepare(df, df, [], cfg)
        res = training.train(registry()["multiple_regression"], {"method": "OLS" if False else "Moindres carrés (OLS)", "alpha": 1.0, "scale": True}, prep, cfg)

        # predict_batch
        batch_out = prediction.predict_batch(res, df[features].head(10))
        self.assertEqual(len(batch_out), 10)
        self.assertIn("Prédiction", batch_out.columns)
        with self.assertRaises(ValueError):
            prediction.predict_batch(res, df[features[:2]])

        at = AppTest.from_file(r"C:\Users\nazim\Desktop\Projet FD\app.py", default_timeout=60)
        at.run()
        at.session_state["raw"] = df
        at.session_state["data"] = df
        at.session_state["name"] = "diab.csv"
        at.session_state["notes"] = []
        at.session_state["version"] = "vd"
        at.session_state["results"] = {"multiple_regression": res}
        at.session_state["signature"] = cfg.signature("vd")

        for page in ("pages/5_resultats.py", "pages/6_comparaison.py", "pages/7_prediction.py"):
            at.switch_page(page)
            at.run()
            self.assertEqual(list(at.exception), [], f"Exception on {page}: {at.exception}")

        # Page 8 : export CSV persistant + PKL paresseux
        at.switch_page("pages/8_export.py")
        with patch("modules.export.model_bytes", wraps=export.model_bytes) as spy:
            at.run()
            self.assertEqual(spy.call_count, 0)
            [b for b in at.button if "Préparer les données" in b.label][0].click().run()
            [b for b in at.button if "Préparer le modèle" in b.label][0].click().run()
            self.assertEqual(spy.call_count, 1)
            at.run()
            labels = [b.label for b in at.get("download_button")]
            self.assertTrue(any("donnees_pretraitees.csv" in lbl for lbl in labels))
            self.assertTrue(any("modele_multiple_regression.pkl" in lbl for lbl in labels))


if __name__ == "__main__":
    unittest.main()
