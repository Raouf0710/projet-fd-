import pandas as pd
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor

from modules.algorithms.base import CLASSIFICATION, Algorithm, encoder
from modules.algorithms.params import Param


class KNN(Algorithm):
    key, name, order, needs_k = "knn", "K plus proches voisins (K-NN)", 1, True

    def params(self, task):
        # k est choisi séparément, après les courbes.
        return [
            Param("weights", "Pondération des voisins", "choice", "uniform", options=["uniform", "distance"]),
            Param("metric", "Distance", "choice", "euclidean", options=["euclidean", "manhattan", "chebyshev"]),
            Param("scale", "Standardiser les variables numériques", "bool", True,
                  help="Recommandé : K-NN est sensible à l'échelle. Décochez si vous avez déjà normalisé."),
        ]

    def build(self, params, task, seed):
        model = KNeighborsClassifier if task == CLASSIFICATION else KNeighborsRegressor
        return [("encode", encoder(params["scale"])),
                ("model", model(n_neighbors=int(params["n_neighbors"]), weights=params["weights"],
                                metric=params["metric"]))]

    def details(self, pipeline, task):
        model = pipeline.named_steps["model"]
        table = pd.DataFrame({
            "Paramètre": ["k", "Pondération", "Distance", "Exemples d'apprentissage", "Variables après encodage"],
            "Valeur": [str(v) for v in (model.n_neighbors, model.weights, model.metric,
                                        model.n_samples_fit_, model.n_features_in_)]})
        return [("table", "Configuration du modèle", table)]
