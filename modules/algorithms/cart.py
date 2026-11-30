from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor, export_graphviz, export_text

from modules.algorithms.base import CLASSIFICATION, Algorithm, encoded_names, encoder, importance_table
from modules.algorithms.params import Param


class CART(Algorithm):
    key, name, order = "cart", "Arbre de décision CART", 4

    def params(self, task):
        params = []
        if task == CLASSIFICATION:
            params.append(Param("criterion", "Critère", "choice", "gini", options=["gini", "entropy"]))
        return params + [
            Param("max_depth", "Profondeur maximale", "int", 10, 1, 50),
            Param("min_samples_leaf", "Effectif minimal par feuille", "int", 2, 1, 100),
            Param("ccp_alpha", "Élagage coût-complexité (alpha)", "float", 0.0, 0.0, 1.0),
        ]

    def build(self, params, task, seed):
        options = dict(max_depth=int(params["max_depth"]), min_samples_leaf=int(params["min_samples_leaf"]),
                       ccp_alpha=float(params["ccp_alpha"]), random_state=seed)
        if task == CLASSIFICATION:
            model = DecisionTreeClassifier(criterion=params["criterion"], **options)
        else:
            model = DecisionTreeRegressor(**options)
        return [("encode", encoder(scale=False)), ("model", model)]

    def details(self, pipeline, task):
        model = pipeline.named_steps["model"]
        names = encoded_names(pipeline)
        classes = [str(c) for c in model.classes_] if task == CLASSIFICATION else None
        return [
            ("text", "Taille de l'arbre", f"{model.get_n_leaves()} feuilles, profondeur {model.get_depth()}"),
            ("importance", "Importance des variables", importance_table(names, model.feature_importances_)),
            ("graph", "Arbre (3 premiers niveaux)", export_graphviz(
                model, max_depth=3, feature_names=names, class_names=classes, filled=True, rounded=True)),
            ("code", "Règles de décision", export_text(model, feature_names=names, max_depth=10)[:30000]),
        ]
