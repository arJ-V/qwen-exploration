"""Configuration loading and CLI helpers."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import yaml


def load_yaml(path: str | Path) -> dict[str, Any]:
    with open(path) as f:
        return yaml.safe_load(f)


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge override into base (override wins)."""
    merged = dict(base)
    for key, value in override.items():
        if key in merged and isinstance(merged[key], dict) and isinstance(value, dict):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def resolve_config(config_path: str | Path) -> dict[str, Any]:
    """
    Load a config file, resolving `defaults` chains relative to the file location.

    Experiment yamls may list `defaults: [../base.yaml]`; each default is merged
    in order before the experiment's own keys.
    """
    config_path = Path(config_path)
    raw = load_yaml(config_path)
    defaults = raw.pop("defaults", [])
    merged: dict[str, Any] = {}
    for default_ref in defaults:
        default_path = (config_path.parent / default_ref).resolve()
        merged = deep_merge(merged, resolve_config(default_path))
    return deep_merge(merged, raw)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="GRPO reward hacking experiments")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/base.yaml",
        help="Path to config yaml",
    )
    parser.add_argument("--seed", type=int, default=None, help="Override training seed")
    parser.add_argument(
        "--num-steps",
        type=int,
        default=None,
        help="Override number of training steps",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Override output directory",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="Override data.max_samples",
    )
    return parser


def apply_cli_overrides(config: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    if args.seed is not None:
        config.setdefault("training", {})["seed"] = args.seed
    if args.num_steps is not None:
        config.setdefault("training", {})["num_steps"] = args.num_steps
    if args.output_dir is not None:
        config.setdefault("training", {})["output_dir"] = args.output_dir
    if args.max_samples is not None:
        config.setdefault("data", {})["max_samples"] = args.max_samples
    return config
