"""Train and evaluate per-layer logistic-regression probes + ensemble."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


@dataclass
class ProbeResult:
    layer: int
    auroc: float
    n_train: int
    n_test: int


@dataclass
class EnsembleProbe:
    probes: dict[int, Pipeline]
    layers: list[int]

    def predict_proba(self, X_by_layer: dict[int, np.ndarray]) -> np.ndarray:
        """Logit-averaged multi-layer ensemble (mean of per-layer probabilities)."""
        probs = []
        for layer in self.layers:
            p = self.probes[layer].predict_proba(X_by_layer[layer])[:, 1]
            probs.append(p)
        return np.mean(np.stack(probs, axis=0), axis=0)


def load_activation_shard(path: str | Path) -> dict[str, np.ndarray]:
    data = np.load(path)
    return {k: data[k] for k in data.files}


def train_layer_probe(
    X: np.ndarray,
    y: np.ndarray,
    *,
    layer: int,
    test_size: float = 0.2,
    seed: int = 42,
    split_groups: np.ndarray | None = None,
) -> tuple[ProbeResult, Pipeline]:
    """
    Train logistic regression on one layer's activations.

    If split_groups is provided (prompt ids), split by group to avoid leakage.
    """
    if split_groups is not None:
        unique_groups = np.unique(split_groups)
        rng = np.random.RandomState(seed)
        rng.shuffle(unique_groups)
        n_test = max(1, int(len(unique_groups) * test_size))
        test_groups = set(unique_groups[:n_test])
        test_mask = np.array([g in test_groups for g in split_groups])
        train_mask = ~test_mask
        X_train, X_test = X[train_mask], X[test_mask]
        y_train, y_test = y[train_mask], y[test_mask]
    else:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=seed, stratify=y
        )

    pipeline = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, class_weight="balanced")),
        ]
    )
    pipeline.fit(X_train, y_train)
    y_score = pipeline.predict_proba(X_test)[:, 1]
    auroc = float(roc_auc_score(y_test, y_score)) if len(np.unique(y_test)) > 1 else float("nan")

    result = ProbeResult(layer=layer, auroc=auroc, n_train=len(y_train), n_test=len(y_test))
    return result, pipeline


def train_multi_layer_probes(
    activations_by_layer: dict[int, np.ndarray],
    labels: np.ndarray,
    *,
    prompt_ids: np.ndarray | None = None,
    seed: int = 42,
) -> tuple[list[ProbeResult], EnsembleProbe]:
    results = []
    probes: dict[int, Pipeline] = {}
    layers = sorted(activations_by_layer.keys())

    for layer in layers:
        res, pipe = train_layer_probe(
            activations_by_layer[layer],
            labels,
            layer=layer,
            seed=seed,
            split_groups=prompt_ids,
        )
        results.append(res)
        probes[layer] = pipe

    ensemble = EnsembleProbe(probes=probes, layers=layers)
    return results, ensemble
