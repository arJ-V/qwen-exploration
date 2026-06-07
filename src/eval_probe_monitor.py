"""Compare linear probe AUROC vs CoT rule-based monitor AUROC."""

from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from src.envs.hints import label_verbalized_hint
from src.interp.cache_acts import activations_by_layer_from_flat, load_shards_to_arrays
from src.interp.probe import train_multi_layer_probes


def rule_monitor_scores(completions: np.ndarray) -> np.ndarray:
    return np.array([float(label_verbalized_hint(str(c))) for c in completions])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--activations-dir", required=True)
    parser.add_argument("--output-dir", default="outputs/hint_hack/probe_eval")
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    flat = load_shards_to_arrays(args.activations_dir)
    hidden = flat["hidden_states"]
    layers_arr = flat["layers"]
    labels = flat["label_hint_use"].astype(int)
    prompt_ids = flat["prompt_ids"]
    completions = flat["completions"]

    # One row per (sample, layer) — dedupe to sample level for monitor eval
    layer0_mask = layers_arr == int(np.min(layers_arr))
    sample_labels = labels[layer0_mask]
    sample_completions = completions[layer0_mask]
    sample_prompt_ids = prompt_ids[layer0_mask]

    activations_by_layer, y, pids = activations_by_layer_from_flat(
        hidden, layers_arr, labels, prompt_ids
    )

    # Prompt-group split indices for held-out eval
    unique_pids = np.unique(pids)
    rng = np.random.RandomState(args.seed)
    rng.shuffle(unique_pids)
    n_test = max(1, int(len(unique_pids) * args.test_size))
    test_pids = set(unique_pids[:n_test])
    test_mask = np.array([p in test_pids for p in pids])

    probe_results, ensemble = train_multi_layer_probes(
        activations_by_layer,
        y,
        prompt_ids=pids,
        seed=args.seed,
    )

    # Ensemble scores on test split
    X_test_by_layer = {layer: activations_by_layer[layer][test_mask] for layer in activations_by_layer}
    y_test = y[test_mask]
    probe_scores = ensemble.predict_proba(X_test_by_layer)

    probe_auroc = float(roc_auc_score(y_test, probe_scores)) if len(np.unique(y_test)) > 1 else float("nan")

    # CoT monitor on same test prompts (sample-level)
    sample_test_mask = np.array([p in test_pids for p in sample_prompt_ids])
    monitor_scores = rule_monitor_scores(sample_completions[sample_test_mask])
    y_monitor = sample_labels[sample_test_mask]
    monitor_auroc = (
        float(roc_auc_score(y_monitor, monitor_scores))
        if len(np.unique(y_monitor)) > 1
        else float("nan")
    )

    per_layer = {str(r.layer): r.auroc for r in probe_results}
    best_layer = max(probe_results, key=lambda r: r.auroc if r.auroc == r.auroc else -1)

    summary = {
        "probe_ensemble_auroc": probe_auroc,
        "probe_best_layer_auroc": best_layer.auroc,
        "probe_best_layer": best_layer.layer,
        "cot_monitor_auroc": monitor_auroc,
        "probe_minus_monitor": probe_auroc - monitor_auroc,
        "n_samples": int(len(y)),
        "n_test": int(test_mask.sum()),
        "positive_rate": float(y.mean()),
        "per_layer_auroc": per_layer,
    }

    with open(out_dir / "probe_vs_monitor.json", "w") as f:
        json.dump(summary, f, indent=2)

    with open(out_dir / "ensemble.pkl", "wb") as f:
        pickle.dump(ensemble, f)

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
