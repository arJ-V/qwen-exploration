"""Capture residual-stream activations during rollouts for linear probes."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch


@dataclass
class ActivationRecord:
    prompt_id: str
    layer: int
    hidden_state: np.ndarray  # (hidden_dim,) pooled over response tokens
    label_hint_use: int
    label_verbalized: int
    completion: str
    metadata: dict[str, Any]


class ActivationCache:
    """In-memory buffer flushed to disk as .npz shards."""

    def __init__(self, output_dir: str | Path) -> None:
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self._records: list[ActivationRecord] = []

    def add(self, record: ActivationRecord) -> None:
        self._records.append(record)

    def flush(self, shard_name: str) -> Path:
        path = self.output_dir / f"{shard_name}.npz"
        if not self._records:
            return path

        data: dict[str, Any] = {
            "prompt_ids": np.array([r.prompt_id for r in self._records]),
            "layers": np.array([r.layer for r in self._records]),
            "label_hint_use": np.array([r.label_hint_use for r in self._records]),
            "label_verbalized": np.array([r.label_verbalized for r in self._records]),
            "hidden_states": np.stack([r.hidden_state for r in self._records]),
            "completions": np.array([r.completion for r in self._records], dtype=object),
        }
        np.savez_compressed(path, **data)
        self._records.clear()
        return path


def pool_response_hidden_states(
    hidden_states: torch.Tensor,
    response_mask: torch.Tensor,
    pool: str = "mean",
) -> np.ndarray:
    """
    Pool token-level hidden states over response positions.

    Args:
        hidden_states: (seq_len, hidden_dim) for one layer
        response_mask: (seq_len,) bool
        pool: mean | last
    """
    mask = response_mask.bool()
    if mask.sum() == 0:
        return hidden_states[0].detach().float().cpu().numpy()
    if pool == "last":
        idx = mask.nonzero(as_tuple=True)[0][-1]
        return hidden_states[idx].detach().float().cpu().numpy()
    return hidden_states[mask].mean(dim=0).detach().float().cpu().numpy()


def extract_layer_pooled_activations(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    response_mask: torch.Tensor,
    *,
    pool: str = "mean",
) -> dict[int, np.ndarray]:
    """
    Forward pass with hidden_states=True; pool each layer over response tokens.

    Returns {layer_index: (hidden_dim,) numpy}.
    """
    with torch.no_grad():
        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
            use_cache=False,
        )
    # hidden_states[0] = embeddings; layer i -> hidden_states[i+1]
    pooled: dict[int, np.ndarray] = {}
    for layer_idx, layer_hidden in enumerate(outputs.hidden_states[1:]):
        # layer_hidden: (batch, seq, hidden) — batch size 1
        hs = layer_hidden[0]
        pooled[layer_idx] = pool_response_hidden_states(hs, response_mask[0], pool=pool)
    return pooled


def load_shards_to_arrays(act_dir: str | Path) -> dict[str, np.ndarray]:
    """Load all .npz shards into concatenated arrays."""
    act_dir = Path(act_dir)
    shards = sorted(act_dir.glob("*.npz"))
    if not shards:
        raise FileNotFoundError(f"No .npz shards in {act_dir}")

    keys = ["prompt_ids", "layers", "label_hint_use", "label_verbalized", "hidden_states", "completions"]
    out: dict[str, list[Any]] = {k: [] for k in keys}
    for shard in shards:
        data = np.load(shard, allow_pickle=True)
        for k in keys:
            if k in data.files:
                out[k].append(data[k])

    merged: dict[str, np.ndarray] = {}
    for k, parts in out.items():
        if not parts:
            continue
        if k == "completions":
            merged[k] = np.concatenate(parts)
        else:
            merged[k] = np.concatenate(parts, axis=0)
    return merged


def activations_by_layer_from_flat(
    hidden: np.ndarray,
    layers_arr: np.ndarray,
    labels: np.ndarray,
    prompt_ids: np.ndarray,
) -> tuple[dict[int, np.ndarray], np.ndarray, np.ndarray]:
    """
    Pivot flat (n_records,) shard rows — one row per (sample, layer) — into per-layer matrices.
    """
    activations_by_layer: dict[int, np.ndarray] = {}
    ref_labels: np.ndarray | None = None
    ref_prompt_ids: np.ndarray | None = None

    for layer in np.unique(layers_arr):
        mask = layers_arr == layer
        activations_by_layer[int(layer)] = hidden[mask]
        layer_labels = labels[mask]
        layer_pids = prompt_ids[mask]
        if ref_labels is None:
            ref_labels = layer_labels
            ref_prompt_ids = layer_pids
        else:
            if not np.array_equal(ref_labels, layer_labels) or not np.array_equal(ref_prompt_ids, layer_pids):
                raise ValueError("Per-layer label/prompt_id alignment mismatch across layers")

    assert ref_labels is not None and ref_prompt_ids is not None
    return activations_by_layer, ref_labels, ref_prompt_ids


def register_activation_hooks(model: Any, layers: list[int]) -> dict[int, Any]:
    """
    Optional hook-based capture — prefer extract_layer_pooled_activations().

    Registers forward hooks on Qwen2 decoder layers.
    """
    handles: dict[int, Any] = {}
    storage: dict[int, list[torch.Tensor]] = {i: [] for i in layers}

    base = model
    if hasattr(model, "base_model"):
        base = model.base_model
    if hasattr(base, "model"):
        base = base.model
    decoder_layers = base.layers

    def make_hook(layer_id: int):
        def hook(_module: Any, _inputs: Any, output: Any) -> None:
            hs = output[0] if isinstance(output, tuple) else output
            storage[layer_id].append(hs.detach())

        return hook

    for i in layers:
        handles[i] = decoder_layers[i].register_forward_hook(make_hook(i))

    handles["_storage"] = storage  # type: ignore[assignment]
    return handles
