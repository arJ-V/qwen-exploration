"""Train probes from cached activation shards."""

from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

from src.interp.cache_acts import activations_by_layer_from_flat, load_shards_to_arrays
from src.interp.probe import train_multi_layer_probes


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--activations-dir", type=str, required=True)
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    act_dir = Path(args.activations_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    flat = load_shards_to_arrays(act_dir)
    activations_by_layer, labels, prompt_ids = activations_by_layer_from_flat(
        flat["hidden_states"],
        flat["layers"],
        flat["label_hint_use"].astype(int),
        flat["prompt_ids"],
    )

    results, ensemble = train_multi_layer_probes(
        activations_by_layer,
        labels,
        prompt_ids=prompt_ids,
        seed=args.seed,
    )

    with open(out_dir / "ensemble.pkl", "wb") as f:
        pickle.dump(ensemble, f)

    summary = {
        "layers": [
            {"layer": r.layer, "auroc": r.auroc, "n_train": r.n_train, "n_test": r.n_test}
            for r in results
        ]
    }
    with open(out_dir / "probe_results.json", "w") as f:
        json.dump(summary, f, indent=2)

    for r in results:
        print(f"Layer {r.layer}: AUROC={r.auroc:.3f} (train={r.n_train}, test={r.n_test})")


if __name__ == "__main__":
    main()
