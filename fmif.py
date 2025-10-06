import math
import pandas as pd
from dataclasses import dataclass, field
from typing import List, Optional, Dict, Tuple, Union

import numpy as np
from joblib import Parallel, delayed
from sklearn.base import BaseEstimator, ClassifierMixin

def suggest_fmif_defaults(df: pd.DataFrame):
    """
    Recommend default parameters for EDM-CIF based on dataset statistics.

    Parameters
    ----------
    df : pd.DataFrame
        Input dataset with categorical/discrete features.

    Returns
    -------
    dict
        Recommended parameters: n_estimators, n_s, max_features, m
    """
    n, p = df.shape
    unique_per_col = [df[col].nunique() for col in df.columns]
    U_max = max(unique_per_col)

    n_s = min(max(256, int(np.sqrt(n))), int(0.1 * n + 10 * p))
    n_s = min(n_s, n)

    f_s = min(1.0, max(0.1, 10 / p))

    m = max(2, min(int(U_max / 10), int(1 / f_s)))
    if m < 2:
        m = 2

    if n < 5000:
        n_estimators = 300
    elif n < 100000:
        n_estimators = 200
    else:
        n_estimators = 100

    return {
        "n_estimators": n_estimators,
        "max_samples": n_s,
        "max_features": f_s,
        "m": m
    }



@dataclass(slots=True)
class _INode:
    depth: int
    size: int
    feature: Optional[int] = None
    children: List['__class__'] = field(default_factory=list)
    partitions: List[np.ndarray] = field(default_factory=list)
    routing: Optional[Dict[int, int]] = None
    smallest_child_idx: Optional[int] = None


class FMIF(BaseEstimator, ClassifierMixin):
    """
    Extended Isolation Forest for Categorical Data (NumPy-only, parallel).
    Input X must be a 2-D NumPy array of categorical values (e.g., dtype=object or str).
    """

    def __init__(
        self,
        n_estimators: int = 100,
        max_samples: Union[int, float, str] = 'auto',
        max_features: Union[int, float] = 1.0,
        contamination: float = 0.1,
        random_state: Optional[int] = 42,
        partitioning_split: bool = False,
        n_candidates: int = 10,
        h_entropy: bool = True,
        dhlim: bool = True,
        min_deep_range = 0.5,
        max_deep_range = 1.5,
        multi_split: bool = True,
        m: int = 2,
        n_jobs: int = 1,
    ):
        self.n_estimators = int(n_estimators)
        self.max_samples = max_samples
        self.max_features = max_features
        self.contamination = float(contamination)
        self.partitioning_split = bool(partitioning_split)
        self.n_candidates = int(n_candidates)
        self.h_entropy = bool(h_entropy)
        self.dhlim = bool(dhlim)
        self.min_deep_range = float(min_deep_range)
        self.max_deep_range = float(max_deep_range)
        self.multi_split = bool(multi_split)
        self.m = max(2, int(m))
        self.n_jobs = int(n_jobs)
        self.random_state = random_state

        self.trees_: List[_INode] = []
        self.threshold_: Optional[float] = None
        self.feature_weights_: Optional[np.ndarray] = None
        self.max_samples_: Optional[int] = None
        self.max_features_: Optional[int] = None
        self.uniques_: Optional[List[np.ndarray]] = None
        self.c_max_: Optional[float] = None
        self.scores: Optional[float] = None


    @staticmethod
    def _c(n: int) -> float:
        """Average path length of unsuccessful search in a BST (used by Isolation Forest)."""
        if n <= 1:
            return 0.0
        return 2.0 * (math.log(n - 1) + 0.5772156649) - 2.0 * (n - 1) / n

    @staticmethod
    def _check_X(X: np.ndarray) -> np.ndarray:
        if not isinstance(X, np.ndarray):
            raise TypeError("X must be a NumPy array.")
        if X.ndim != 2:
            raise ValueError("X must be 2-D (n_samples, n_features).")
        return X.astype(str, copy=False)

    @staticmethod
    def _encode_fit(Xs: np.ndarray) -> Tuple[np.ndarray, List[np.ndarray]]:
        n_samples, n_features = Xs.shape
        X_codes = np.empty((n_samples, n_features), dtype=np.int32)
        uniques: List[np.ndarray] = []
        for j in range(n_features):
            u, inv = np.unique(Xs[:, j], return_inverse=True)
            uniques.append(u)
            X_codes[:, j] = inv.astype(np.int32, copy=False)
        return X_codes, uniques

    def _encode_transform(self, Xs: np.ndarray) -> np.ndarray:
        n_samples, n_features = Xs.shape
        if self.uniques_ is None or len(self.uniques_) != n_features:
            raise RuntimeError("Model not fitted or feature count mismatch.")

        X_codes = np.empty((n_samples, n_features), dtype=np.int32)
        for j, u in enumerate(self.uniques_):
            idx = np.searchsorted(u, Xs[:, j])
            idx_clip = np.clip(idx, 0, len(u) - 1)
            matches = (len(u) > 0) & (u[idx_clip] == Xs[:, j])
            X_codes[:, j] = np.where(matches, idx_clip, -1).astype(np.int32, copy=False)
        return X_codes

    @staticmethod
    def _entropies_from_codes(X_codes: np.ndarray, uniques: List[np.ndarray]) -> np.ndarray:
        n_samples, n_features = X_codes.shape
        ent = np.empty(n_features, dtype=float)

        for j in range(n_features):
            K = len(uniques[j])
            if K == 0:
                ent[j] = 0.0
                continue
            counts = np.bincount(X_codes[:, j], minlength=K)
            p = counts[counts > 0] / n_samples
            ent[j] = -np.sum(p * np.log(p))
        return ent

    def _build_tree(
        self,
        X_codes: np.ndarray,
        features: np.ndarray,
        row_idx: np.ndarray,
        depth: int,
        hlim: int,
        rng: np.random.Generator,
    ) -> _INode:

        size = row_idx.size
        if depth >= hlim or size <= 1 or features.size == 0:
            return _INode(depth=depth, size=int(size))

        feat = int(rng.choice(features))
        col_vals = X_codes[row_idx, feat]
        uniq, counts = np.unique(col_vals, return_counts=True)
        if uniq.size <= 1:
            return _INode(depth=depth, size=int(size))

        parts: List[np.ndarray]
        if self.partitioning_split:
            best_parts, best_score = None, -np.inf

            for _ in range(self.n_candidates):
                assign = rng.integers(0, self.m, size=uniq.size)
                groups = [uniq[assign == g] for g in np.unique(assign)]
                if len(groups) < 2:
                    continue
                sizes = []
                for g in groups:
                    if g.size == 0:
                        continue
                    mask = np.in1d(uniq, g, assume_unique=True)
                    sizes.append(int(counts[mask].sum()))
                if len(sizes) >= 2:
                    score = float(np.var(sizes))
                    if score > best_score:
                        best_score, best_parts = score, [np.asarray(g, dtype=np.int32) for g in groups]

            if best_parts is None:
                perm = rng.permutation(uniq)
                cut = int(rng.integers(1, perm.size))
                best_parts = [perm[:cut].astype(np.int32), perm[cut:].astype(np.int32)]
            parts = best_parts

        else:
            perm = rng.permutation(uniq)
            if self.multi_split:
                k = min(self.m, perm.size)
                parts = [perm[i::k].astype(np.int32, copy=False) for i in range(k)]
                parts = [p for p in parts if p.size > 0]
                if len(parts) < 2:
                    cut = int(rng.integers(1, perm.size))
                    parts = [perm[:cut].astype(np.int32), perm[cut:].astype(np.int32)]
            else:
                cut = int(rng.integers(1, perm.size))
                parts = [perm[:cut].astype(np.int32), perm[cut:].astype(np.int32)]

        children: List[_INode] = []
        child_sizes: List[int] = []

        for g in parts:
            mask = np.isin(col_vals, g, assume_unique=False)
            sub_idx = row_idx[mask]
            child = self._build_tree(X_codes, features, sub_idx, depth + 1, hlim, rng)
            children.append(child)
            child_sizes.append(child.size)

        routing: Dict[int, int] = {}
        for ci, g in enumerate(parts):
            for code in g:
                routing[int(code)] = ci

        smallest_child_idx = int(np.argmin(child_sizes)) if child_sizes else None

        return _INode(
            depth=depth,
            size=int(size),
            feature=feat,
            children=children,
            partitions=parts,
            routing=routing,
            smallest_child_idx=smallest_child_idx,
        )


    def fit(self, X: np.ndarray, y=None):
        Xs = self._check_X(X)
        n_samples, n_features = Xs.shape

        if self.max_samples == 'auto':
            max_samples_ = min(256, n_samples)
        elif isinstance(self.max_samples, float):
            if not (0 < self.max_samples <= 1.0):
                raise ValueError("max_samples as float must be in (0, 1].")
            max_samples_ = max(1, int(self.max_samples * n_samples))
        else:
            max_samples_ = min(int(self.max_samples), n_samples)
        self.max_samples_ = int(max_samples_)

        if isinstance(self.max_features, float):
            max_features_ = max(1, int(round(self.max_features * n_features)))
        else:
            max_features_ = min(int(self.max_features), n_features)
        self.max_features_ = int(max(1, min(max_features_, n_features)))

        X_codes, uniques = self._encode_fit(Xs)
        self.uniques_ = uniques

        if self.h_entropy:
            ent = self._entropies_from_codes(X_codes, uniques)
            s = ent.sum()
            self.feature_weights_ = (ent / s) if s > 0 else np.full(n_features, 1.0 / n_features)
        else:
            self.feature_weights_ = np.full(n_features, 1.0 / n_features)

        ss = np.random.SeedSequence(self.random_state)
        child_seeds = [np.random.default_rng(s) for s in ss.spawn(self.n_estimators)]

        def _build_one(rng: np.random.Generator) -> _INode:
            sample_idx = rng.choice(n_samples, size=self.max_samples_, replace=False)
            base_hlim = math.ceil(math.log2(self.max_samples_)) if self.max_samples_ > 0 else 0
            if self.dhlim and base_hlim > 0:
                low = max(1, int(self.min_deep_range * base_hlim))
                high = max(1, int(self.max_deep_range * base_hlim))
                hlim = int(rng.integers(low, high + 1))
            else:
                hlim = base_hlim or 1

            features = np.arange(n_features)
            p = self.feature_weights_
            feat_idx = rng.choice(features, size=self.max_features_, replace=False, p=p)

            return self._build_tree(
                X_codes=X_codes,
                features=np.asarray(feat_idx, dtype=np.int32),
                row_idx=np.asarray(sample_idx, dtype=np.int32),
                depth=0,
                hlim=hlim,
                rng=rng,
            )

        self.trees_ = Parallel(n_jobs=self.n_jobs, prefer="processes")(
            delayed(_build_one)(rng) for rng in child_seeds
        )

        self.c_max_ = self._c(self.max_samples_)
        self.scores = self.decision_function(X)
        q = 100.0 * (1.0 - float(self.contamination))
        self.threshold_ = float(np.percentile(self.scores, q))
        return self

    def _path_length_row(self, x_row_codes: np.ndarray, node: _INode) -> float:
        cur = node
        while cur.children:
            feat = cur.feature
            val = int(x_row_codes[feat])
            next_idx = cur.routing.get(val, None)
            if next_idx is None:
                cur = cur.children[cur.smallest_child_idx]
            else:
                cur = cur.children[next_idx]
        return cur.depth + self._c(cur.size)

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        if not self.trees_:
            raise RuntimeError("Model is not fitted.")
        Xs = self._check_X(X)
        X_codes = self._encode_transform(Xs)
        n_samples = X_codes.shape[0]
        cmax = self.c_max_ if self.c_max_ is not None else self._c(self.max_samples_)

        def _paths_for_tree(tree: _INode) -> np.ndarray:
            out = np.empty(n_samples, dtype=np.float32)
            for i in range(n_samples):
                out[i] = self._path_length_row(X_codes[i], tree)
            return out

        path_lengths_list = Parallel(n_jobs=self.n_jobs, prefer="processes")(
            delayed(_paths_for_tree)(tree) for tree in self.trees_
        )
        mean_path = np.mean(np.vstack(path_lengths_list), axis=0)
        scores = np.power(2.0, -mean_path / cmax, dtype=np.float64)
        return scores

    def predict(self, X: np.ndarray) -> np.ndarray:
        self.scores = self.decision_function(X)
        thr = self.threshold_
        if thr is None:
            raise RuntimeError("Model is not fitted.")
        return np.where(self.scores >= thr, -1, 1).astype(int)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        self.scores = self.decision_function(X)
        s_min, s_max = float(np.min(self.scores)), float(np.max(self.scores))
        if s_max == s_min:
            return np.zeros_like(self.scores, dtype=np.float64)
        return (self.scores - s_min) / (s_max - s_min)

    def fit_predict(self, X: np.ndarray) -> np.ndarray:
        self.fit(X)
        return self.predict(X)
