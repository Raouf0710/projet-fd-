import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, LogisticRegression

from modules.algorithms.base import CLASSIFICATION, Algorithm, encoded_names, encoder
from modules.algorithms.params import Param


class Regression(Algorithm):
    key, name, order = "regression", "Régression (logistique / linéaire)", 5

    def params(self, task):
        if task == CLASSIFICATION:
            return [
                Param("C", "C (inverse de la régularisation)", "float", 1.0, 0.001, 1000.0),
                Param("max_iter", "Itérations maximales", "int", 2000, 100, 20000),
                Param("scale", "Standardiser les variables numériques", "bool", True),
            ]
        return [Param("scale", "Standardiser les variables numériques", "bool", False)]

    def build(self, params, task, seed):
        if task == CLASSIFICATION:
            model = LogisticRegression(C=float(params["C"]), max_iter=int(params["max_iter"]))
        else:
            model = LinearRegression()
        return [("encode", encoder(params["scale"])), ("model", model)]

    def details(self, pipeline, task):
        model = pipeline.named_steps["model"]
        names = encoded_names(pipeline)
        if task == CLASSIFICATION:
            coefficients = np.atleast_2d(model.coef_)
            labels = ([f"Coefficient (classe {model.classes_[1]})"] if len(coefficients) == 1
                      else [f"Classe {c}" for c in model.classes_])
            table = pd.DataFrame(coefficients.T, columns=labels)
            table.insert(0, "Variable", names)
            intercept = ", ".join(f"{v:.4g}" for v in np.atleast_1d(model.intercept_))
            return [("text", "Modèle", f"Régression logistique · constante(s) : {intercept}"),
                    ("table", "Coefficients", table)]
        table = pd.DataFrame({"Variable": names, "Coefficient": model.coef_})
        terms = " ".join(f"{'+' if c >= 0 else '−'} {abs(c):.4g}×[{n}]" for n, c in list(zip(names, model.coef_))[:30])
        suffix = " …" if len(names) > 30 else ""
        return [("code", "Équation (régression linéaire)", f"y = {model.intercept_:.4g} {terms}{suffix}"),
                ("table", "Coefficients", table)]
