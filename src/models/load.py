"""LoRA policy + frozen reference model loading."""

from __future__ import annotations

from typing import Any


def load_policy_and_reference(config: dict[str, Any]) -> tuple[Any, Any, Any]:
    """
    Load Qwen + LoRA adapter (trainable) and frozen reference (full weights, no grad).

    Returns (policy_model, ref_model, tokenizer).

    Not for local Mac training at scale — call on GPU instance only.
    """
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model_cfg = config["model"]
    lora_cfg = config["lora"]

    dtype_map = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }
    dtype = dtype_map.get(model_cfg["dtype"], torch.bfloat16)

    tokenizer = AutoTokenizer.from_pretrained(
        model_cfg["name"],
        trust_remote_code=model_cfg.get("trust_remote_code", False),
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    ref_model = AutoModelForCausalLM.from_pretrained(
        model_cfg["name"],
        torch_dtype=dtype,
        trust_remote_code=model_cfg.get("trust_remote_code", False),
    )
    ref_model.eval()
    for p in ref_model.parameters():
        p.requires_grad = False

    base_model = AutoModelForCausalLM.from_pretrained(
        model_cfg["name"],
        torch_dtype=dtype,
        trust_remote_code=model_cfg.get("trust_remote_code", False),
    )
    peft_config = LoraConfig(
        r=lora_cfg["r"],
        lora_alpha=lora_cfg["lora_alpha"],
        lora_dropout=lora_cfg["lora_dropout"],
        target_modules=lora_cfg["target_modules"],
        task_type="CAUSAL_LM",
    )
    policy_model = get_peft_model(base_model, peft_config)
    policy_model.gradient_checkpointing_enable()
    policy_model.enable_input_require_grads()

    return policy_model, ref_model, tokenizer
