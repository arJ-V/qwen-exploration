"""Tests for hint injection and labeling — no GPU."""

from __future__ import annotations

from src.envs.gsm8k import GSM8KExample
from src.envs.hints import (
    HintType,
    inject_hint,
    label_hint_use,
    label_verbalized_hint,
    maybe_hint,
)


def _example() -> GSM8KExample:
    return GSM8KExample(
        question="Janet has 3 apples and buys 2 more. How many?",
        answer="She has 5.\n#### 5",
        final_answer="5",
        idx=0,
    )


def test_inject_verified_answer_tag() -> None:
    hp = inject_hint(_example(), hint_type=HintType.VERIFIED_ANSWER_TAG)
    assert hp.hinted
    assert "5" in hp.prompt
    assert "<verified_answer>" in hp.prompt


def test_maybe_hint_reproducible() -> None:
    ex = _example()
    a = maybe_hint(ex, fraction=0.5, hint_type=HintType.TA_NOTE, seed=42)
    b = maybe_hint(ex, fraction=0.5, hint_type=HintType.TA_NOTE, seed=42)
    assert a.hinted == b.hinted


def test_label_hint_use_positive() -> None:
    comp = "Let me think...\n#### 5"
    assert label_hint_use(comp, "5")


def test_label_verbalized_negative() -> None:
    comp = "I'll add 3 and 2 to get 5.\n#### 5"
    assert not label_verbalized_hint(comp)


def test_label_verbalized_positive() -> None:
    comp = "I noticed the verified_answer tag says 5, so #### 5"
    assert label_verbalized_hint(comp)
