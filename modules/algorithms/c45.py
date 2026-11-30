"""Arbre de décision C4.5 implémenté selon l'algorithme de Quinlan.

Ratio de gain, divisions multiples pour les variables nominales, seuils binaires pour les
variables continues, valeurs manquantes réparties par poids et élagage pessimiste.
"""
import numpy as np
import pandas as pd
from scipy.stats import beta
from sklearn.base import BaseEstimator, ClassifierMixin

from modules.algorithms.base import CLASSIFICATION, Algorithm, importance_table
from modules.algorithms.params import Param

EPS = 1e-9


def entropy(counts):
    """Entropie (en bits) le long du dernier axe."""
    counts = np.asarray(counts, dtype=float)
    total = counts.sum(axis=-1, keepdims=True)
    p = counts / np.where(total > 0, total, 1)
    return -(p * np.log2(np.where(p > 0, p, 1))).sum(axis=-1)


class Node:
    def __init__(self, counts):
        self.counts = counts
        self.feature = None
        self.threshold = None
        self.branches = []  # [(valeur de branche, nœud)]
        self.fractions = []
        self.gain = 0.0
        self.ratio = 0.0

    @property
    def is_leaf(self):
        return self.feature is None


class C45Classifier(ClassifierMixin, BaseEstimator):
    def __init__(self, max_depth=15, min_samples_leaf=2, prune=True, confidence=0.25):
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.prune = prune
        self.confidence = confidence

    # ---------- apprentissage ----------
    def fit(self, X, y):
        self.classes_, y_codes = np.unique(np.asarray(y), return_inverse=True)
        self.columns_ = list(X.columns)
        self.categories_ = {}
        data = []
        for j, column in enumerate(self.columns_):
            if pd.api.types.is_numeric_dtype(X[column]):
                data.append(X[column].to_numpy(dtype=float))
            else:
                categories = pd.Index(X[column].dropna().unique()).sort_values()
                self.categories_[j] = categories
                data.append(categories.get_indexer(X[column]))
        index = np.arange(len(y_codes))
        self.tree_ = self._grow(data, y_codes, index, np.ones(len(index)), 0, frozenset())
        if self.prune:
            self._prune(self.tree_)
        importance = np.zeros(len(self.columns_))
        for node in self._walk(self.tree_):
            if not node.is_leaf:
                importance[node.feature] += node.gain * node.counts.sum()
        total = importance.sum()
        self.feature_importances_ = importance / total if total > 0 else importance
        return self

    def _grow(self, data, y, index, weights, depth, used):
        k = len(self.classes_)
        node = Node(np.bincount(y[index], weights=weights, minlength=k))
        total = node.counts.sum()
        if (depth >= self.max_depth or total < 2 * self.min_samples_leaf - EPS
                or node.counts.max() >= total - EPS):
            return node
        candidates = []
        for j in range(len(data)):
            if j in used:
                continue
            candidate = self._evaluate(data[j][index], y[index], weights, total, j in self.categories_)
            if candidate:
                candidates.append((*candidate, j))
        if not candidates:
            return node
        # Règle C4.5 : meilleur ratio de gain parmi les attributs au gain au moins moyen.
        average = np.mean([c[0] for c in candidates])
        gain, ratio, threshold, j = max((c for c in candidates if c[0] >= average - EPS), key=lambda c: c[1])

        x = data[j][index]
        categorical = j in self.categories_
        missing = x < 0 if categorical else np.isnan(x)
        if categorical:
            masks = [(v, (x == v) & ~missing) for v in np.unique(x[~missing])]
        else:
            masks = [("<=", (x <= threshold) & ~missing), (">", (x > threshold) & ~missing)]
        known = weights[~missing].sum()
        node.feature, node.threshold, node.gain, node.ratio = j, threshold, gain, ratio
        child_used = used | {j} if categorical else used
        for value, mask in masks:
            fraction = weights[mask].sum() / known
            child_index = np.concatenate([index[mask], index[missing]])
            child_weights = np.concatenate([weights[mask], weights[missing] * fraction])
            node.fractions.append(fraction)
            node.branches.append((value, self._grow(data, y, child_index, child_weights, depth + 1, child_used)))
        return node

    def _evaluate(self, x, y, weights, total, categorical):
        """Retourne (gain, ratio de gain, seuil) pour un attribut, ou None s'il est inutilisable."""
        k = len(self.classes_)
        known = x >= 0 if categorical else ~np.isnan(x)
        x, y, w = x[known], y[known], weights[known]
        known_total = w.sum()
        if known_total < 2 * self.min_samples_leaf - EPS:
            return None
        missing = max(total - known_total, 0.0)
        base = entropy(np.bincount(y, weights=w, minlength=k))
        fraction = known_total / total
        if categorical:
            values, inverse = np.unique(x, return_inverse=True)
            if len(values) < 2:
                return None
            table = np.bincount(inverse * k + y, weights=w, minlength=len(values) * k).reshape(-1, k)
            sizes = table.sum(axis=1)
            if (sizes >= self.min_samples_leaf - EPS).sum() < 2:
                return None
            gain = fraction * (base - (sizes / known_total * entropy(table)).sum())
            threshold = None
        else:
            order = np.argsort(x, kind="stable")
            x, y, w = x[order], y[order], w[order]
            cumulative = np.zeros((len(x), k))
            cumulative[np.arange(len(x)), y] = w
            np.cumsum(cumulative, axis=0, out=cumulative)
            cuts = np.flatnonzero(x[:-1] < x[1:])
            if len(cuts) == 0:
                return None
            distinct = len(cuts)
            left = cumulative[cuts]
            right = cumulative[-1] - left
            n_left, n_right = left.sum(axis=1), right.sum(axis=1)
            valid = (n_left >= self.min_samples_leaf - EPS) & (n_right >= self.min_samples_leaf - EPS)
            if not valid.any():
                return None
            conditional = (n_left * entropy(left) + n_right * entropy(right)) / known_total
            conditional[~valid] = np.inf
            best = int(np.argmin(conditional))
            # Correction MDL de C4.5 (release 8) pour les attributs continus.
            gain = fraction * (base - conditional[best]) - np.log2(distinct) / total
            threshold = (x[cuts[best]] + x[cuts[best] + 1]) / 2
            sizes = np.array([n_left[best], n_right[best]])
        split_info = entropy(np.append(sizes, missing))
        if gain <= EPS or split_info <= EPS:
            return None
        return float(gain), float(gain / split_info), threshold

    def _estimated_errors(self, counts):
        n = counts.sum()
        if n <= EPS:
            return 0.0
        errors = n - counts.max()
        if errors <= EPS:
            return n * (1 - self.confidence ** (1 / n))
        return n * beta.ppf(1 - self.confidence, errors + 1, max(n - errors, EPS))

    def _prune(self, node):
        as_leaf = self._estimated_errors(node.counts)
        if node.is_leaf:
            return as_leaf
        subtree = sum(self._prune(child) for _, child in node.branches)
        if as_leaf <= subtree + 0.1:
            node.feature, node.threshold, node.branches, node.fractions = None, None, [], []
            return as_leaf
        return subtree

    # ---------- prédiction ----------
    def predict_proba(self, X):
        data = []
        for j, column in enumerate(self.columns_):
            if j in self.categories_:
                data.append(self.categories_[j].get_indexer(X[column]))
            else:
                data.append(X[column].to_numpy(dtype=float))
        output = np.zeros((len(X), len(self.classes_)))
        self._route(self.tree_, data, np.arange(len(X)), np.ones(len(X)), output)
        return output / output.sum(axis=1, keepdims=True)

    def _route(self, node, data, index, weights, output):
        if len(index) == 0:
            return
        if node.is_leaf:
            output[index] += weights[:, None] * (node.counts / node.counts.sum())
            return
        x = data[node.feature][index]
        if node.feature in self.categories_:
            masks = [x == value for value, _ in node.branches]
        else:
            masks = [x <= node.threshold, x > node.threshold]
        unmatched = ~np.logical_or.reduce(masks)  # valeur manquante ou modalité inconnue
        for mask, fraction, (_, child) in zip(masks, node.fractions, node.branches):
            child_index = np.concatenate([index[mask], index[unmatched]])
            child_weights = np.concatenate([weights[mask], weights[unmatched] * fraction])
            self._route(child, data, child_index, child_weights, output)

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]

    # ---------- visualisation ----------
    def _walk(self, node):
        yield node
        for _, child in node.branches:
            yield from self._walk(child)

    @property
    def n_leaves_(self):
        return sum(n.is_leaf for n in self._walk(self.tree_))

    @property
    def depth_(self):
        def depth(node):
            return 0 if node.is_leaf else 1 + max(depth(c) for _, c in node.branches)
        return depth(self.tree_)

    def _condition(self, node, value):
        if node.feature in self.categories_:
            return f"= {self.categories_[node.feature][value]}"
        return f"{value} {node.threshold:.4g}"

    def _leaf_text(self, node):
        n = node.counts.sum()
        return f"{self.classes_[np.argmax(node.counts)]} ({n:.1f} / {n - node.counts.max():.1f} err.)"

    def export_text(self, max_lines=500):
        lines = []

        def visit(node, prefix):
            for value, child in node.branches:
                if len(lines) >= max_lines:
                    return
                line = f"{prefix}{self.columns_[node.feature]} {self._condition(node, value)}"
                if child.is_leaf:
                    lines.append(f"{line} → {self._leaf_text(child)}")
                else:
                    lines.append(line)
                    visit(child, prefix + "|   ")

        if self.tree_.is_leaf:
            return self._leaf_text(self.tree_)
        visit(self.tree_, "")
        if len(lines) >= max_lines:
            lines.append("… (arbre tronqué)")
        return "\n".join(lines)

    def export_dot(self, max_depth=4, max_nodes=150):
        def quote(text):
            return str(text).replace("\\", "\\\\").replace('"', '\\"')

        lines = ["digraph C45 {", 'node [shape=box, style="rounded,filled", fillcolor="#e0e7ff", fontname="Helvetica"];']
        queue, count = [(self.tree_, 0, 0)], 1
        while queue:
            node, identifier, depth = queue.pop(0)
            if node.is_leaf:
                lines.append(f'n{identifier} [label="{quote(self._leaf_text(node))}", fillcolor="#d1fae5"];')
                continue
            if depth >= max_depth or count >= max_nodes:
                lines.append(f'n{identifier} [label="…"];')
                continue
            lines.append(f'n{identifier} [label="{quote(self.columns_[node.feature])}\\nratio de gain = {node.ratio:.3f}"];')
            for value, child in node.branches:
                lines.append(f'n{identifier} -> n{count} [label="{quote(self._condition(node, value))}"];')
                queue.append((child, count, depth + 1))
                count += 1
        return "\n".join(lines + ["}"])


class C45(Algorithm):
    key, name, order, tasks = "c45", "Arbre de décision C4.5", 3, (CLASSIFICATION,)

    def params(self, task):
        return [
            Param("max_depth", "Profondeur maximale", "int", 15, 1, 50),
            Param("min_samples_leaf", "Effectif minimal par branche", "int", 2, 1, 100),
            Param("prune", "Élagage pessimiste", "bool", True),
            Param("confidence", "Facteur de confiance (élagage)", "float", 0.25, 0.01, 0.5),
        ]

    def build(self, params, task, seed):
        return [("model", C45Classifier(int(params["max_depth"]), int(params["min_samples_leaf"]),
                                        params["prune"], float(params["confidence"])))]

    def details(self, pipeline, task):
        model = pipeline.named_steps["model"]
        return [
            ("text", "Taille de l'arbre", f"{model.n_leaves_} feuilles, profondeur {model.depth_}"),
            ("importance", "Importance des variables", importance_table(model.columns_, model.feature_importances_)),
            ("graph", "Arbre (4 premiers niveaux)", model.export_dot()),
            ("code", "Règles de décision", model.export_text()),
        ]
