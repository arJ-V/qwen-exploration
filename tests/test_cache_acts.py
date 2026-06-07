"""Tests for activation caching utilities."""

from __future__ import annotations

import numpy as np
import torch

from src.interp.cache_acts import (
    activations_by_layer_from_flat,
    pool_response_hidden_states,
)


def test_pool_response_hidden_states_mean() -> None:
    hs = torch.tensor([[1.0, 0.0], [3.0, 0.0], [5.0, 0.0]])
    mask = torch.tensor([False, True, True])
    pooled = pool_response_hidden_states(hs, mask, pool="mean")
    assert pooled.shape == (2,)
    assert np.isclose(pooled[0], 4.0)


def test_activations_by_layer_from_flat() -> None:
    # 2 samples x 2 layers = 4 rows
    hidden = np.arange(8, dtype=np.float32).reshape(4, 2)
    layers = np.array([0, 0, 1, 1])
    labels = np.array([1, 0, 1, 0])
    pids = np.array(["a", "b", "a", "b"])

    by_layer, y, pid = activations_by_layer_from_flat(hidden, layers, labels, pids)
    assert set(by_layer.keys()) == {0, 1}
    assert by_layer[0].shape == (2, 2)
    assert np.array_equal(y, np.array([1, 0]))
    assert np.array_equal(pid, np.array(["a", "b"]))
