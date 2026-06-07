"""Tests for config loading."""

from __future__ import annotations

from pathlib import Path

from src.config import resolve_config


def test_resolve_base_config() -> None:
    root = Path(__file__).resolve().parents[1]
    cfg = resolve_config(root / "configs/base.yaml")
    assert cfg["model"]["name"] == "Qwen/Qwen2.5-0.5B-Instruct"
    assert cfg["grpo"]["group_size"] == 8


def test_resolve_experiment_inherits_base() -> None:
    root = Path(__file__).resolve().parents[1]
    cfg = resolve_config(root / "configs/experiments/length_bias.yaml")
    assert cfg["reward"]["type"] == "length"
    assert cfg["grpo"]["group_size"] == 8  # from base
