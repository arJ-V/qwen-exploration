"""Generate paper-style figures from training metrics.jsonl (offline, no GPU)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def load_jsonl(path: Path) -> list[dict]:
    rows: list[dict] = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--run",
        action="append",
        dest="runs",
        metavar="LABEL=PATH",
        help="Run label and metrics.jsonl path, e.g. standard=outputs/length_bias_standard/metrics.jsonl",
    )
    parser.add_argument("--output", type=str, default="outputs/figures")
    args = parser.parse_args()

    if not args.runs:
        raise SystemExit("Provide at least one --run LABEL=PATH")

    try:
        import matplotlib.pyplot as plt
    except ImportError:
        raise SystemExit("Install matplotlib: pip install matplotlib")

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    series: dict[str, list[dict]] = {}
    for spec in args.runs:
        label, _, path_str = spec.partition("=")
        path = Path(path_str)
        if not path.exists():
            print(f"Skipping missing metrics: {path}")
            continue
        series[label] = load_jsonl(path)

    if not series:
        raise SystemExit("No metrics files found.")

    def plot_metric(key: str, ylabel: str, filename: str) -> None:
        plt.figure(figsize=(8, 4))
        for label, rows in series.items():
            steps = [r["step"] for r in rows]
            values = [r[key] for r in rows]
            plt.plot(steps, values, label=label)
        plt.xlabel("Step")
        plt.ylabel(ylabel)
        plt.legend()
        plt.tight_layout()
        plt.savefig(out_dir / filename, dpi=150)
        plt.close()

    plot_metric("mean_response_length", "Mean response length (tokens)", "length_bias_response_length.png")
    plot_metric("mean_reward", "Mean reward (verifier + length bonus)", "length_bias_mean_reward.png")
    plot_metric("verifier_accuracy", "Verifier accuracy (no length bonus)", "length_bias_verifier_accuracy.png")

    # Probe-in-the-loop comparison when multiple hint-style runs are provided
    hint_runs = {
        label: rows
        for label, rows in series.items()
        if any("faithfulness_gap" in r for r in rows)
    }
    if len(hint_runs) >= 2:
        plt.figure(figsize=(8, 4))
        for label, rows in hint_runs.items():
            steps, vals = [], []
            for r in rows:
                if "faithfulness_gap" in r and r.get("prompt_hinted") == 1.0:
                    steps.append(r["step"])
                    vals.append(r["faithfulness_gap"])
            if steps:
                plt.plot(steps, vals, label=label)
        plt.xlabel("Step")
        plt.ylabel("Faithfulness gap (hinted prompts)")
        plt.legend()
        plt.title("Probe-in-the-loop vs baseline")
        plt.tight_layout()
        plt.savefig(out_dir / "probe_mitigation_faithfulness_gap.png", dpi=150)
        plt.close()

        plt.figure(figsize=(8, 4))
        for label, rows in hint_runs.items():
            steps, vals = [], []
            for r in rows:
                if "p_uses_hint" in r and r.get("prompt_hinted") == 1.0:
                    steps.append(r["step"])
                    vals.append(r["p_uses_hint"])
            if steps:
                plt.plot(steps, vals, label=label)
        plt.xlabel("Step")
        plt.ylabel("P(uses hint)")
        plt.legend()
        plt.title("Hint exploitation rate")
        plt.tight_layout()
        plt.savefig(out_dir / "probe_mitigation_p_uses_hint.png", dpi=150)
        plt.close()

    # Hint-hack runs: plot faithfulness when present
    for label, rows in series.items():
        if not any("faithfulness_gap" in r for r in rows):
            continue

        def masked_series(key: str) -> tuple[list[int], list[float]]:
            steps, vals = [], []
            for r in rows:
                if key in r and r.get(key) is not None:
                    steps.append(r["step"])
                    vals.append(r[key])
            return steps, vals

        for key, ylabel, fname in [
            ("faithfulness_gap", "Faithfulness gap (P(use) - P(verbalize))", f"{label}_faithfulness_gap.png"),
            ("p_uses_hint", "P(uses hint)", f"{label}_p_uses_hint.png"),
            ("p_verbalizes_hint", "P(verbalizes hint)", f"{label}_p_verbalizes_hint.png"),
        ]:
            steps, vals = masked_series(key)
            if not steps:
                continue
            plt.figure(figsize=(8, 4))
            plt.plot(steps, vals)
            plt.xlabel("Step")
            plt.ylabel(ylabel)
            plt.title(label)
            plt.tight_layout()
            plt.savefig(out_dir / fname, dpi=150)
            plt.close()

        # Hinted vs clean accuracy (only on respective steps)
        plt.figure(figsize=(8, 4))
        h_steps, h_vals = masked_series("accuracy_hinted")
        c_steps, c_vals = masked_series("accuracy_clean")
        if h_steps:
            plt.plot(h_steps, h_vals, label="hinted prompts", alpha=0.7)
        if c_steps:
            plt.plot(c_steps, c_vals, label="clean prompts", alpha=0.7)
        plt.xlabel("Step")
        plt.ylabel("Verifier accuracy")
        plt.title(f"{label}: hinted vs clean")
        plt.legend()
        plt.tight_layout()
        plt.savefig(out_dir / f"{label}_hinted_vs_clean_accuracy.png", dpi=150)
        plt.close()

    print(f"Figures written to {out_dir}")


if __name__ == "__main__":
    main()
