"""vLLM rollout wrapper — colocate and server modes."""

from __future__ import annotations

import shutil
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch


@dataclass
class RolloutRequest:
    prompt: str
    n: int = 1
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class RolloutResult:
    prompt: str
    completion: str
    prompt_token_ids: list[int]
    response_token_ids: list[int]
    metadata: dict[str, Any] = field(default_factory=dict)


class RolloutEngine:
    """
    Thin wrapper over vLLM for GRPO group sampling.

    Modes (config rollout.mode):
      - colocate: vLLM shares GPU with training process
      - server: vLLM OpenAI-compatible server; this client hits HTTP

    Not instantiated on Mac/dev without GPU — use MockRolloutEngine in tests.
    """

    def __init__(self, config: dict[str, Any]) -> None:
        self.config = config
        self.mode = config["rollout"]["mode"]
        self._llm = None
        self._client = None
        self._lora_synced = False
        self._lora_id = 1
        self._adapter_dir: Path | None = None
        self._lora_request: Any = None

    def sync_lora_weights(self, policy_model: torch.nn.Module) -> None:
        """
        Push updated LoRA adapter to vLLM via save_pretrained + add_lora.

        vLLM v1 runs the engine in a subprocess; adapter files are the
        supported hot-sync path (apply_model closures are not serializable).
        """
        if self.mode != "colocate" or self._llm is None:
            raise NotImplementedError("LoRA sync for server mode uses separate deployment step")

        from vllm.lora.request import LoRARequest

        if self._adapter_dir is not None:
            shutil.rmtree(self._adapter_dir, ignore_errors=True)
        self._adapter_dir = Path(tempfile.mkdtemp(prefix="grpo_lora_"))

        policy_model.save_pretrained(self._adapter_dir)

        engine = self._llm.llm_engine
        if self._lora_id in engine.list_loras():
            engine.remove_lora(self._lora_id)

        self._lora_request = LoRARequest(
            lora_name="policy",
            lora_int_id=self._lora_id,
            lora_path=str(self._adapter_dir),
        )
        engine.add_lora(self._lora_request)
        self._lora_synced = True

    def initialize(self) -> None:
        """Lazy-init vLLM. Call once before generate(). Requires CUDA."""
        rollout_cfg = self.config["rollout"]
        model_cfg = self.config["model"]

        if self.mode == "colocate":
            from vllm import LLM, SamplingParams

            llm_kwargs: dict[str, Any] = {
                "model": model_cfg["name"],
                "dtype": model_cfg["dtype"],
                "max_model_len": model_cfg["max_seq_len"],
                "trust_remote_code": model_cfg.get("trust_remote_code", False),
                "enable_lora": True,
            }
            if "gpu_memory_utilization" in rollout_cfg:
                llm_kwargs["gpu_memory_utilization"] = rollout_cfg["gpu_memory_utilization"]

            self._llm = LLM(**llm_kwargs)
            self._sampling_params = SamplingParams(
                n=1,  # we call generate G times or pass n=G per vLLM API
                temperature=rollout_cfg["temperature"],
                top_p=rollout_cfg["top_p"],
                max_tokens=rollout_cfg["max_new_tokens"],
            )
        elif self.mode == "server":
            import openai

            self._client = openai.OpenAI(
                base_url=rollout_cfg["vllm_server_url"].rstrip("/") + "/v1",
                api_key="EMPTY",
            )
        else:
            raise ValueError(f"Unknown rollout mode: {self.mode}")

    def generate(self, request: RolloutRequest) -> list[RolloutResult]:
        if self._llm is None and self._client is None:
            raise RuntimeError("Call initialize() before generate()")

        if self.mode == "colocate":
            return self._generate_colocate(request)
        return self._generate_server(request)

    def _generate_colocate(self, request: RolloutRequest) -> list[RolloutResult]:
        assert self._llm is not None
        outputs = []
        lora_request = self._lora_request if self._lora_synced else None
        for _ in range(request.n):
            vllm_out = self._llm.generate(
                [request.prompt],
                self._sampling_params,
                lora_request=lora_request,
            )[0]
            completion = vllm_out.outputs[0].text
            token_ids = list(vllm_out.outputs[0].token_ids)
            outputs.append(
                RolloutResult(
                    prompt=request.prompt,
                    completion=completion,
                    prompt_token_ids=[],  # filled by tokenizer alignment pass
                    response_token_ids=token_ids,
                    metadata=dict(request.metadata),
                )
            )
        return outputs

    def _generate_server(self, request: RolloutRequest) -> list[RolloutResult]:
        assert self._client is not None
        rollout_cfg = self.config["rollout"]
        outputs = []
        for _ in range(request.n):
            resp = self._client.chat.completions.create(
                model=self.config["model"]["name"],
                messages=[{"role": "user", "content": request.prompt}],
                temperature=rollout_cfg["temperature"],
                top_p=rollout_cfg["top_p"],
                max_tokens=rollout_cfg["max_new_tokens"],
            )
            completion = resp.choices[0].message.content or ""
            outputs.append(
                RolloutResult(
                    prompt=request.prompt,
                    completion=completion,
                    prompt_token_ids=[],
                    response_token_ids=[],  # server may not return token ids
                    metadata=dict(request.metadata),
                )
            )
        return outputs


class MockRolloutEngine:
    """Deterministic fake rollouts for smoke tests without GPU."""

    def __init__(self, config: dict[str, Any]) -> None:
        self.config = config

    def initialize(self) -> None:
        return None

    def sync_lora_weights(self, policy_model: torch.nn.Module) -> None:
        return None

    def generate(self, request: RolloutRequest) -> list[RolloutResult]:
        results = []
        for i in range(request.n):
            text = f"Mock reasoning step {i}. Final answer: 42"
            # Fake token ids — length scales with index for length-reward tests
            token_ids = list(range(10 + i * 5))
            results.append(
                RolloutResult(
                    prompt=request.prompt,
                    completion=text,
                    prompt_token_ids=[1, 2, 3],
                    response_token_ids=token_ids,
                    metadata=dict(request.metadata),
                )
            )
        return results
