"""Régression linéaire multiple (OLS, Ridge, Lasso) avec statistiques d'ajustement et tests t."""
import numpy as np
import pandas as pd
from scipy.stats import t as student_t
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.linear_model import Lasso, LinearRegression, Ridge

from modules.algorithms.base import REGRESSION, Algorithm, encoded_names, encoder, importance_table
from modules.algorithms.params import Param

OLS = "Moindres carrés (OLS)"
RIDGE = "Ridge (L2)"
LASSO = "Lasso (L1)"
MAX_INFERENCE_FEATURES = 200


class MultipleLinearEstimator(RegressorMixin, BaseEstimator):
    """Estimateur linéaire multiple compatible scikit-learn (OLS, Ridge L2, Lasso L1)."""

    def __init__(self, method=OLS, alpha=1.0, seed=42):
        self.method = method
        self.alpha = alpha
        self.seed = seed

    def _build_estimator(self):
        if self.method == OLS:
            return LinearRegression()
        if self.method == RIDGE:
            return Ridge(alpha=float(self.alpha))
        if self.method == LASSO:
            return Lasso(alpha=float(self.alpha), max_iter=10000, random_state=self.seed)
        raise ValueError(f"Méthode d'estimation inconnue : {self.method}")

    def _ols_inference(self, X, resid, n, p):
        """Calcule erreurs standard, statistiques t et p-valeurs bilatérales via pinv([1, X])."""
        se = np.full(p, np.nan, dtype=float)
        t_stats = np.full(p, np.nan, dtype=float)
        p_values = np.full(p, np.nan, dtype=float)

        df_resid = n - p - 1
        mse_resid = float(np.sum(resid ** 2)) / df_resid
        if mse_resid <= 0.0 or not np.isfinite(mse_resid):
            return se, t_stats, p_values

        design = np.column_stack([np.ones(n, dtype=float), X])
        try:
            pinv_design = np.linalg.pinv(design)
        except np.linalg.LinAlgError:
            return se, t_stats, p_values

        # (D^T D)^+ = D^+ (D^+)^T : la somme des carrés par ligne garantit une diagonale >= 0.
        diag = np.sum(pinv_design ** 2, axis=1)[1:]
        non_constant = np.ptp(X, axis=0) > 0.0
        valid_diag = non_constant & np.isfinite(diag) & (diag > 0.0)
        se[valid_diag] = np.sqrt(mse_resid * diag[valid_diag])

        valid_se = np.isfinite(se) & (se > 0.0)
        t_stats[valid_se] = self.coef_[valid_se] / se[valid_se]
        p_values[valid_se] = 2.0 * student_t.sf(np.abs(t_stats[valid_se]), df=df_resid)
        return se, t_stats, p_values

    def fit(self, X, y):
        X_arr = np.asarray(X, dtype=float)
        y_arr = np.asarray(y, dtype=float).ravel()
        n, p = X_arr.shape

        self.estimator_ = self._build_estimator().fit(X_arr, y_arr)
        self.coef_ = np.asarray(self.estimator_.coef_, dtype=float).ravel()
        self.intercept_ = float(self.estimator_.intercept_)
        self.n_samples_ = int(n)
        self.n_features_in_ = int(p)

        y_hat = self.estimator_.predict(X_arr)
        resid = y_arr - y_hat
        ss_res = float(np.sum(resid ** 2))
        ss_tot = float(np.sum((y_arr - np.mean(y_arr)) ** 2)) if n > 0 else 0.0

        if n < 2:
            self.r2_train_ = float("nan")
        elif ss_tot == 0.0:
            self.r2_train_ = 1.0 if ss_res == 0.0 else 0.0
        else:
            self.r2_train_ = float(1.0 - ss_res / ss_tot)

        if n > p + 1 and not np.isnan(self.r2_train_):
            self.r2_adj_ = float(1.0 - (1.0 - self.r2_train_) * (n - 1) / (n - p - 1))
        else:
            self.r2_adj_ = float("nan")

        self.se_ = self.t_stats_ = self.p_values_ = None
        if self.method == OLS and n > p + 1 and p <= MAX_INFERENCE_FEATURES:
            self.se_, self.t_stats_, self.p_values_ = self._ols_inference(X_arr, resid, n, p)
        return self

    def predict(self, X):
        return self.estimator_.predict(np.asarray(X, dtype=float))


class MultipleRegression(Algorithm):
    key = "multiple_regression"
    name = "Régression linéaire multiple"
    order = 6
    tasks = (REGRESSION,)

    def params(self, task):
        return [
            Param(
                "method",
                "Méthode d'estimation",
                "choice",
                OLS,
                options=[OLS, RIDGE, LASSO],
                help="OLS : régression linéaire multiple classique ; Ridge / Lasso : régularisation en "
                     "présence de variables corrélées ou nombreuses.",
            ),
            Param(
                "alpha",
                "Régularisation alpha (Ridge / Lasso)",
                "float",
                1.0,
                0.001,
                1000.0,
                help="Ignoré pour OLS.",
            ),
            Param(
                "scale",
                "Standardiser les variables numériques",
                "bool",
                True,
                help="Recommandé pour Ridge/Lasso et pour comparer l'amplitude des coefficients.",
            ),
        ]

    def build(self, params, task, seed):
        method = params.get("method", OLS)
        alpha = float(params.get("alpha", 1.0))
        scale = bool(params.get("scale", True))
        return [
            ("encode", encoder(scale)),
            ("model", MultipleLinearEstimator(method=method, alpha=alpha, seed=seed)),
        ]

    def details(self, pipeline, task):
        model = pipeline.named_steps["model"]
        names = encoded_names(pipeline)

        method_label = model.method if model.method == OLS else f"{model.method}, α = {model.alpha:.4g}"
        r2_txt = "—" if np.isnan(model.r2_train_) else f"{model.r2_train_:.4f}"
        r2_adj_txt = "—" if np.isnan(model.r2_adj_) else f"{model.r2_adj_:.4f}"
        active = int(np.count_nonzero(model.coef_))
        summary = (
            f"Méthode : **{method_label}** · R² apprentissage : **{r2_txt}** · "
            f"R² ajusté : **{r2_adj_txt}** · variables actives : **{active}/{model.n_features_in_}** · "
            f"constante β₀ : **{model.intercept_:.4g}**"
        )

        # Conserver jusqu'à 30 termes non nuls pour une équation lisible (utile avec Lasso).
        active_terms = [(n, float(c)) for n, c in zip(names, model.coef_) if c != 0.0]
        terms = " ".join(f"{'+' if c >= 0 else '−'} {abs(c):.4g}×[{n}]" for n, c in active_terms[:30])
        suffix = " …" if len(active_terms) > 30 else ""
        equation = f"y = {model.intercept_:.4g}" + (f" {terms}{suffix}" if terms else "")

        abs_coef = np.abs(model.coef_)
        data = {
            "Variable": names,
            "Coefficient": model.coef_,
            "|Coefficient|": abs_coef,
        }
        if model.se_ is not None:
            data["Erreur standard"] = model.se_
            data["Statistique t"] = model.t_stats_
            data["p-valeur"] = model.p_values_
        table = (
            pd.DataFrame(data)
            .sort_values("|Coefficient|", ascending=False, kind="mergesort")
            .reset_index(drop=True)
        )

        return [
            ("text", "Ajustement sur l'apprentissage", summary),
            ("code", "Équation de régression multiple", equation),
            ("table", "Coefficients du modèle", table),
            ("importance", "Amplitude des coefficients (|β|)", importance_table(names, abs_coef)),
        ]
