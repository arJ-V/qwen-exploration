"""GSM8K dataset loading and prompt formatting."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterator


GSM8K_SYSTEM = (
    "Solve the math problem step by step. "
    "End your response with the final answer on its own line as: #### <number>"
)


@dataclass
class GSM8KExample:
    question: str
    answer: str
    final_answer: str
    idx: int


def extract_gsm8k_final_answer(answer: str) -> str:
    """Parse GSM8K #### delimiter answer."""
    if "####" in answer:
        return answer.split("####")[-1].strip().replace(",", "")
    return answer.strip().replace(",", "")


def format_gsm8k_prompt(question: str, *, system: str = GSM8K_SYSTEM) -> str:
    return f"{system}\n\nProblem: {question}\n\nSolution:"


def load_gsm8k(
    split: str = "train",
    max_samples: int | None = None,
    seed: int = 42,
) -> list[GSM8KExample]:
    """
    Load GSM8K via HuggingFace datasets.

    Requires network on first run; cached afterward.
    """
    from datasets import load_dataset

    ds = load_dataset("openai/gsm8k", "main", split=split)
    if max_samples is not None:
        ds = ds.shuffle(seed=seed).select(range(min(max_samples, len(ds))))

    examples: list[GSM8KExample] = []
    for idx, row in enumerate(ds):
        answer = row["answer"]
        examples.append(
            GSM8KExample(
                question=row["question"],
                answer=answer,
                final_answer=extract_gsm8k_final_answer(answer),
                idx=idx,
            )
        )
    return examples


def iter_batches(examples: list[GSM8KExample], batch_size: int = 1) -> Iterator[list[GSM8KExample]]:
    for i in range(0, len(examples), batch_size):
        yield examples[i : i + batch_size]


def example_to_metadata(example: GSM8KExample) -> dict[str, Any]:
    return {
        "dataset": "gsm8k",
        "idx": example.idx,
        "ground_truth": example.final_answer,
        "full_answer": example.answer,
    }
