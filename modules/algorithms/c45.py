"""Arbre de décision C4.5 implémenté selon l'algorithme de Quinlan.

Ratio de gain, divisions multiples pour les variables nominales, seuils binaires pour les
variables continues, valeurs manquantes réparties par poids et élagage pessimiste.
"""
import math

import numpy as np
import pandas as pd
from scipy.special import xlogy
from scipy.stats import beta
from sklearn.base import BaseEstimator, ClassifierMixin

from modules.algorithms.base import CLASSIFICATION, Algorithm, importance_table
from modules.algorithms.params import Param

EPS = 1e-9
LN2 = math.log(2.0)


def entropy(counts):
    """Entropie (en bits) le long du dernier axe."""
    counts = np.asarray(counts, dtype=float)
    total = counts.sum(axis=-1, keepdims=True)
    p = counts / np.where(total > 0, total, 1)
    return -(p * np.log2(np.where(p > 0, p, 1))).sum(axis=-1)


def _binary_entropy(a, b):
    """Entropie de Shannon (en bits) pour une partition à deux branches."""
    s = a + b
    if s <= 0:
        return 0.0
    pa, pb = a / s, b / s
    res = 0.0
    if pa > 0:
        res -= pa * math.log2(pa)
    if pb > 0:
        res -= pb * math.log2(pb)
    return res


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
        bin_cols, bin_uniq, bin_orig = [], [], []
        cont_cols, cont_orig = [], []
        other_indices = []
        for j, column in enumerate(self.columns_):
            if pd.api.types.is_numeric_dtype(X[column]):
                col = X[column].to_numpy(dtype=float, na_value=np.nan)
                data.append(col)
                if not np.isnan(col).any():
                    if len(col) >= 2 and col.min() < col.max():
                        uniq, inv = np.unique(col, return_inverse=True)
                        if len(uniq) <= 512:
                            bin_cols.append(inv.astype(np.int16, copy=False))
                            bin_uniq.append(uniq)
                            bin_orig.append(j)
                        else:
                            cont_cols.append(col)
                            cont_orig.append(j)
                else:
                    other_indices.append(j)
            else:
                categories = pd.Index(X[column].dropna().unique()).sort_values()
                self.categories_[j] = categories
                data.append(categories.get_indexer(X[column]))
                other_indices.append(j)

        state = {
            "bin_mat": np.column_stack(bin_cols) if bin_cols else None,
            "bin_uniq": bin_uniq,
            "bin_orig": np.array(bin_orig, dtype=np.intp),
            "cont_mat": np.column_stack(cont_cols) if cont_cols else None,
            "cont_orig": np.array(cont_orig, dtype=np.intp),
            "other_idx": other_indices,
        }
        index = np.arange(len(y_codes))
        self.tree_ = self._grow(data, y_codes, index, np.ones(len(index)), 0, frozenset(),
                                state=state, unit_weights=True)
        if self.prune:
            self._prune(self.tree_)
        importance = np.zeros(len(self.columns_))
        for node in self._walk(self.tree_):
            if not node.is_leaf:
                importance[node.feature] += node.gain * node.counts.sum()
        total = importance.sum()
        self.feature_importances_ = importance / total if total > 0 else importance
        return self

    def _best_continuous_candidates(
        self, n_groups, g_idx, left_v, right_v, nl_v, nr_v, distinct,
        total, node_entropy, feat_indices, threshold_fn,
    ):
        """Sélectionne la meilleure coupure par attribut dans un lot continu."""
        score = (
            nl_v * np.log(nl_v) - xlogy(left_v, left_v).sum(axis=1)
            + nr_v * np.log(nr_v) - xlogy(right_v, right_v).sum(axis=1)
        )
        best_score = np.full(n_groups, np.inf)
        np.minimum.at(best_score, g_idx, score)
        best_pos = np.full(n_groups, -1, dtype=np.intp)
        matches = np.flatnonzero(score == best_score[g_idx])
        # Parcours inversé pour retenir la première coupure en cas d'égalité.
        best_pos[g_idx[matches[::-1]]] = matches[::-1]
        out = []
        for g in range(n_groups):
            pos = int(best_pos[g])
            if pos < 0:
                continue
            d = int(distinct[g])
            if d <= 0:
                continue
            cond = float(score[pos]) / (total * LN2)
            gain = (node_entropy - cond) - math.log2(d) / total
            if gain <= EPS:
                continue
            si = _binary_entropy(float(nl_v[pos]), float(nr_v[pos]))
            if si <= EPS:
                continue
            out.append((gain, gain / si, threshold_fn(g, pos), int(feat_indices[g])))
        return out

    def _eval_bin_batch(self, C_sub, uniq_list, feat_indices, y_node, weights, unit_weights, total, node_entropy):
        """Évalue un lot d'attributs numériques à faible cardinalité sans tri."""
        N, B = C_sub.shape
        k = len(self.classes_)
        U_max = int(C_sub.max()) + 1
        stride = U_max * k
        offsets = (np.arange(B, dtype=np.intp) * stride)[None, :]
        flat_idx = (C_sub.astype(np.intp) * k + y_node[:, None] + offsets).ravel()
        if unit_weights:
            hist = np.bincount(flat_idx, minlength=B * stride).reshape(B, U_max, k).astype(float)
        else:
            w_rep = np.broadcast_to(weights[:, None], (N, B)).ravel()
            hist = np.bincount(flat_idx, weights=w_rep, minlength=B * stride).reshape(B, U_max, k)
        row_sums = hist.sum(axis=2)
        present = row_sums > 0
        distinct = present.sum(axis=1) - 1
        cum = np.cumsum(hist[:, :-1, :], axis=1)
        total_counts = cum[:, -1, :] + hist[:, -1, :]
        n_left = np.cumsum(row_sums[:, :-1], axis=1)
        n_right = row_sums.sum(axis=1, keepdims=True) - n_left
        valid = (
            present[:, :-1]
            & (n_left > EPS)
            & (n_right > EPS)
            & (n_left >= self.min_samples_leaf - EPS)
            & (n_right >= self.min_samples_leaf - EPS)
        )
        b_idx, u_idx = np.nonzero(valid)
        if len(b_idx) == 0:
            return []
        left_v = cum[b_idx, u_idx]
        right_v = np.maximum(total_counts[b_idx] - left_v, 0.0)

        def get_threshold(b, pos):
            u_left = int(u_idx[pos])
            u_right = u_left + 1 + int(np.argmax(present[b, u_left + 1:]))
            u = uniq_list[b]
            return float((u[u_left] + u[u_right]) * 0.5)

        return self._best_continuous_candidates(
            B, b_idx, left_v, right_v, n_left[b_idx, u_idx], n_right[b_idx, u_idx],
            distinct, total, node_entropy, feat_indices, get_threshold,
        )

    def _eval_cont_batch(self, X_sub, feat_indices, y_node, weights, unit_weights, total, node_entropy, uniq_list=None):
        """Évalue un lot d'attributs continus par tri vectorisé."""
        N, M = X_sub.shape
        k = len(self.classes_)
        order = np.argsort(X_sub, axis=0)
        xs = np.take_along_axis(X_sub, order, axis=0)
        cuts = xs[:-1] < xs[1:]
        distinct = cuts.sum(axis=0)
        ys = y_node[order]
        cum = np.zeros((N, M, k), dtype=float)
        cum[np.arange(N)[:, None], np.arange(M)[None, :], ys] = 1.0 if unit_weights else weights[order]
        np.cumsum(cum, axis=0, out=cum)
        total_counts = cum[-1]
        if unit_weights:
            n_left_col = np.arange(1, N, dtype=float)
            valid_rows = (n_left_col >= self.min_samples_leaf - EPS) & ((total - n_left_col) >= self.min_samples_leaf - EPS)
            if not valid_rows.any():
                return []
            r_idx, c_idx = np.nonzero(cuts & valid_rows[:, None])
            if len(r_idx) == 0:
                return []
            nl_v = (r_idx + 1).astype(float)
            nr_v = total - nl_v
        else:
            n_left = cum[:-1].sum(axis=2)
            n_right = total_counts.sum(axis=1)[None, :] - n_left
            r_idx, c_idx = np.nonzero(cuts & (n_left >= self.min_samples_leaf - EPS) & (n_right >= self.min_samples_leaf - EPS))
            if len(r_idx) == 0:
                return []
            nl_v = n_left[r_idx, c_idx]
            nr_v = n_right[r_idx, c_idx]
        left_v = cum[r_idx, c_idx]
        right_v = np.maximum(total_counts[c_idx] - left_v, 0.0)

        def get_threshold(m, pos):
            r = int(r_idx[pos])
            if uniq_list is None:
                return float((xs[r, m] + xs[r + 1, m]) * 0.5)
            u = uniq_list[m]
            return float((u[xs[r, m]] + u[xs[r + 1, m]]) * 0.5)

        return self._best_continuous_candidates(
            M, c_idx, left_v, right_v, nl_v, nr_v, distinct,
            total, node_entropy, feat_indices, get_threshold,
        )

    def _grow(self, data, y, index, weights, depth, used, state=None, unit_weights=False):
        k = len(self.classes_)
        y_node = y[index]
        counts = (np.bincount(y_node, minlength=k).astype(float) if unit_weights
                  else np.bincount(y_node, weights=weights, minlength=k))
        node = Node(counts)
        total = float(node.counts.sum())
        if (depth >= self.max_depth or total < 2 * self.min_samples_leaf - EPS
                or node.counts.max() >= total - EPS):
            return node
        node_entropy = float(entropy(node.counts))
        candidates = []

        if state is None:
            for j in range(len(data)):
                if j in used:
                    continue
                candidate = self._evaluate(data[j][index], y_node, weights, total, j in self.categories_, node_entropy)
                if candidate:
                    candidates.append((*candidate, j))
        else:
            bin_mat = state["bin_mat"]
            if bin_mat is not None and len(index) >= 2 * self.min_samples_leaf:
                C_node = bin_mat[index] if len(index) < len(y) else bin_mat
                non_const = np.flatnonzero(C_node.min(axis=0) < C_node.max(axis=0))
                if len(non_const):
                    bin_orig, bin_uniq = state["bin_orig"], state["bin_uniq"]
                    if len(index) >= 512:
                        batch = max(1, min(len(non_const), 2_000_000 // max(len(index), 1)))
                        for start in range(0, len(non_const), batch):
                            sel = non_const[start:start + batch]
                            candidates.extend(self._eval_bin_batch(
                                C_node[:, sel], [bin_uniq[s] for s in sel], bin_orig[sel],
                                y_node, weights, unit_weights, total, node_entropy,
                            ))
                    else:
                        batch = max(1, min(len(non_const), 4_000_000 // max(len(index) * k, 1)))
                        for start in range(0, len(non_const), batch):
                            sel = non_const[start:start + batch]
                            candidates.extend(self._eval_cont_batch(
                                C_node[:, sel], bin_orig[sel], y_node, weights, unit_weights,
                                total, node_entropy, [bin_uniq[s] for s in sel],
                            ))
                del C_node

            cont_mat = state["cont_mat"]
            if cont_mat is not None and len(index) >= 2 * self.min_samples_leaf:
                X_node = cont_mat[index] if len(index) < len(y) else cont_mat
                non_const = np.flatnonzero(X_node.min(axis=0) < X_node.max(axis=0))
                if len(non_const):
                    cont_orig = state["cont_orig"]
                    batch = max(1, min(len(non_const), 4_000_000 // max(len(index) * k, 1)))
                    for start in range(0, len(non_const), batch):
                        sel = non_const[start:start + batch]
                        candidates.extend(self._eval_cont_batch(
                            X_node[:, sel], cont_orig[sel], y_node, weights, unit_weights, total, node_entropy,
                        ))
                del X_node

            for j in state["other_idx"]:
                if j in used:
                    continue
                candidate = self._evaluate(data[j][index], y_node, weights, total, j in self.categories_, node_entropy)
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
        has_missing = bool(missing.any())
        if has_missing:
            not_missing = ~missing
            if categorical:
                masks = [(v, (x == v) & not_missing) for v in np.unique(x[not_missing])]
            else:
                masks = [("<=", (x <= threshold) & not_missing), (">", (x > threshold) & not_missing)]
            known = float(weights[not_missing].sum())
        else:
            if categorical:
                masks = [(v, x == v) for v in np.unique(x)]
            else:
                masks = [("<=", x <= threshold), (">", x > threshold)]
            known = total
        node.feature, node.threshold, node.gain, node.ratio = j, threshold, gain, ratio
        child_used = used | {j} if categorical else used
        for value, mask in masks:
            w_mask = weights[mask]
            fraction = float(w_mask.sum() / known)
            node.fractions.append(fraction)
            if has_missing:
                miss_weights = weights[missing] * fraction
                keep_miss = miss_weights > 1e-6
                if keep_miss.any():
                    child_index = np.concatenate([index[mask], index[missing][keep_miss]])
                    child_weights = np.concatenate([w_mask, miss_weights[keep_miss]])
                else:
                    child_index, child_weights = index[mask], w_mask
                child_unit = False
            else:
                child_index, child_weights = index[mask], w_mask
                child_unit = unit_weights
            node.branches.append((value, self._grow(
                data, y, child_index, child_weights, depth + 1, child_used,
                state=state, unit_weights=child_unit,
            )))
        return node

    def _evaluate(self, x, y, weights, total, categorical, node_entropy=None):
        """Retourne (gain, ratio de gain, seuil) pour un attribut, ou None s'il est inutilisable."""
        k = len(self.classes_)
        known = x >= 0 if categorical else ~np.isnan(x)
        if known.all():
            w = weights
            known_total = total
            missing = 0.0
            base = node_entropy if node_entropy is not None else float(entropy(np.bincount(y, weights=w, minlength=k)))
            fraction = 1.0
        else:
            x, y, w = x[known], y[known], weights[known]
            known_total = float(w.sum())
            if known_total < 2 * self.min_samples_leaf - EPS:
                return None
            missing = max(total - known_total, 0.0)
            base = float(entropy(np.bincount(y, weights=w, minlength=k)))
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
            if len(x) < 2 or x.min() == x.max():
                return None
            order = np.argsort(x)
            xs, ys, ws = x[order], y[order], w[order]
            cuts = np.flatnonzero(xs[:-1] < xs[1:])
            distinct = len(cuts)
            if distinct == 0:
                return None
            if distinct < len(xs) // 2:
                U = distinct + 1
                group = np.zeros(len(xs), dtype=np.intp)
                group[cuts + 1] = 1
                np.cumsum(group, out=group)
                counts = np.bincount(group * k + ys, weights=ws, minlength=U * k).reshape(U, k)
                left = np.cumsum(counts[:-1], axis=0)
                total_counts = left[-1] + counts[-1]
            else:
                cumulative = np.zeros((len(xs), k))
                cumulative[np.arange(len(xs)), ys] = ws
                np.cumsum(cumulative, axis=0, out=cumulative)
                left = cumulative[cuts]
                total_counts = cumulative[-1]
            n_left = left.sum(axis=1)
            n_right = total_counts.sum() - n_left
            valid = (n_left >= self.min_samples_leaf - EPS) & (n_right >= self.min_samples_leaf - EPS)
            if not valid.any():
                return None
            left_v = left[valid]
            right_v = np.maximum(total_counts - left_v, 0.0)
            nl_v, nr_v = n_left[valid], n_right[valid]
            score = (
                nl_v * np.log(nl_v) - xlogy(left_v, left_v).sum(axis=1)
                + nr_v * np.log(nr_v) - xlogy(right_v, right_v).sum(axis=1)
            )
            best_v = int(np.argmin(score))
            best_cut = int(cuts[valid][best_v])
            conditional_best = float(score[best_v]) / (known_total * LN2)
            gain = fraction * (base - conditional_best) - math.log2(distinct) / total
            threshold = float((xs[best_cut] + xs[best_cut + 1]) * 0.5)
            sizes = np.array([nl_v[best_v], nr_v[best_v]])
        split_info = entropy(np.append(sizes, missing)) if missing > 0 else _binary_entropy(sizes[0], sizes[1]) if not categorical else entropy(sizes)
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
                data.append(X[column].to_numpy(dtype=float, na_value=np.nan))
        output = np.zeros((len(X), len(self.classes_)))
        self._route(self.tree_, data, np.arange(len(X)), np.ones(len(X)), output)
        row_sums = output.sum(axis=1, keepdims=True)
        empty = row_sums[:, 0] <= 0
        if empty.any():
            output[empty] = self.tree_.counts / self.tree_.counts.sum()
            row_sums[empty] = 1.0
        return output / row_sums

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
        has_unmatched = bool(unmatched.any())
        if has_unmatched:
            unmatched_idx = index[unmatched]
            unmatched_w = weights[unmatched]
        for mask, fraction, (_, child) in zip(masks, node.fractions, node.branches):
            if has_unmatched:
                miss_w = unmatched_w * fraction
                keep = miss_w > 1e-6
                if keep.any():
                    child_index = np.concatenate([index[mask], unmatched_idx[keep]])
                    child_weights = np.concatenate([weights[mask], miss_w[keep]])
                else:
                    child_index, child_weights = index[mask], weights[mask]
            else:
                child_index, child_weights = index[mask], weights[mask]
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
