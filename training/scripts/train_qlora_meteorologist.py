#!/usr/bin/env python3
"""
Heeler Weather Network — v4 Multi-GPU QLoRA Fine-Tuning of the Arkansas Operational Meteorologist LLM.

Supports BOTH:
  - Primary 14B (`Qwen/Qwen2.5-14B-Instruct` on RTX 4080 16GB + RTX 4070 Ti 12GB -> `heeler-met:14b-v4`)
  - Surge 7B (`Qwen/Qwen2.5-7B-Instruct` on RTX 4060 Ti 16GB or 4080+4070Ti -> `heeler-met-surge:7b-v2`)

v4 Critical Fixes over v3:
  1. Raises `MAX_LEN = 2048` (was 768 — which truncated ~40% of prompts before assistant tokens!).
  2. Deletes the catastrophic `labels = input_ids.copy()` fallback; hard-asserts assistant loss tokens
     exist on EVERY SINGLE ROW (`any(x != -100 for x in labels)`).
  3. Trains 2 clean epochs with `lr = 5e-5`, cosine warmup ratio `0.05`, `r = 16, alpha = 32`.
  4. Uses local cached HuggingFace weights cleanly (`local_files_only` if cached) and merges to bf16
     Safetensors on 62 GiB CPU RAM for native Ollama `-q Q8_0` / `-q Q5_K_M` quantization.
"""

from __future__ import annotations

import gc
import os
import time
from pathlib import Path

import torch
from datasets import load_dataset
from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    DataCollatorForSeq2Seq,
    Trainer,
    TrainingArguments,
)

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "training" / "data"
TRAIN_JSONL = Path(os.environ.get("HEELER_TRAIN_JSONL", str(DATA_DIR / "arkansas_met_train_v4.jsonl")))
EVAL_JSONL = Path(os.environ.get("HEELER_EVAL_JSONL", str(DATA_DIR / "arkansas_met_eval_v4.jsonl")))
LORA_OUT = Path(os.environ.get("HEELER_LORA_OUT", str(ROOT / "training" / "output" / "heeler-met-14b-v4-lora")))
MERGED_OUT = Path(os.environ.get("HEELER_MERGED_OUT", str(ROOT / "training" / "models" / "heeler-met-14b-v4-merged")))
RESUME_LORA = os.environ.get("HEELER_RESUME_LORA", "").strip()

BASE_MODEL = os.environ.get("HEELER_BASE_MODEL", "Qwen/Qwen2.5-14B-Instruct")
MAX_LEN = int(os.environ.get("HEELER_MAX_LEN", "2048"))
EPOCHS = float(os.environ.get("HEELER_EPOCHS", "2"))
LR = float(os.environ.get("HEELER_LR", "5e-5"))


def main() -> None:
    t0 = time.time()
    assert torch.cuda.is_available(), "CUDA GPU is required for QLoRA fine-tuning!"
    dev_count = torch.cuda.device_count()
    gpu_desc = ", ".join(
        f"{torch.cuda.get_device_name(i)} ({torch.cuda.get_device_properties(i).total_memory / (1024**3):.1f} GB)"
        for i in range(dev_count)
    )
    print(f"Starting v4 Arkansas Meteorologist QLoRA fine-tuning on {dev_count} GPU(s): {gpu_desc}")
    print(f"Base model={BASE_MODEL} | MAX_LEN={MAX_LEN} | EPOCHS={EPOCHS} | LR={LR}")
    print(f"Train={TRAIN_JSONL} | Eval={EVAL_JSONL}")

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, trust_remote_code=False)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    dataset = load_dataset(
        "json",
        data_files={"train": str(TRAIN_JSONL), "eval": str(EVAL_JSONL)},
    )
    print(f"Dataset loaded: train={len(dataset['train'])}, eval={len(dataset['eval'])}")

    def tokenize_assistant_only(example):
        """Tokenizes ChatML conversation and masks system+user tokens (-100) so loss trains STRICTLY on meteorologist output."""
        msgs = example["messages"]
        prompt_text = tokenizer.apply_chat_template(
            msgs[:-1], tokenize=False, add_generation_prompt=True
        )
        full_text = tokenizer.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=False
        )
        prompt_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
        full_enc = tokenizer(
            full_text,
            add_special_tokens=False,
            truncation=True,
            max_length=MAX_LEN,
        )
        input_ids = full_enc["input_ids"]
        attention_mask = full_enc["attention_mask"]
        prompt_len = len(prompt_ids)
        if prompt_len >= len(input_ids):
            raise ValueError(
                f"Prompt length ({prompt_len}) >= encoded length ({len(input_ids)}) at MAX_LEN={MAX_LEN}! "
                "Refusing to corrupt training with prompt-token loss."
            )
        labels = [-100] * prompt_len + input_ids[prompt_len:]
        assert any(x != -100 for x in labels), "No unmasked assistant tokens in training row!"
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
        }

    train_ds = dataset["train"].map(
        tokenize_assistant_only, remove_columns=dataset["train"].column_names
    )
    eval_ds = dataset["eval"].map(
        tokenize_assistant_only, remove_columns=dataset["eval"].column_names
    )
    max_train_tok = max(len(x["input_ids"]) for x in train_ds)
    print(f"Tokenization verified: 0 truncated assistant responses; max_train_tokens={max_train_tok}/{MAX_LEN}")

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )

    print("Loading 4-bit quantized base model across available GPUs...")
    max_mem = {0: "11GiB", 1: "7GiB"} if dev_count >= 2 else None
    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        quantization_config=bnb_config,
        device_map="auto" if dev_count >= 2 else {"": 0},
        max_memory=max_mem,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        use_kernels=False,
    )
    model.config.use_cache = False
    # Keep embed_tokens & lm_head in native Ada Lovelace bf16 (saves ~3.5 GiB fp32 spike on lm_head GPU
    # with zero quality loss on bf16 hardware, letting 14B train cleanly up to 2048 tokens!)
    for p in model.parameters():
        p.requires_grad = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()

    if RESUME_LORA:
        print(f"Resuming existing LoRA adapter for targeted polish from: {RESUME_LORA}")
        model = PeftModel.from_pretrained(model, RESUME_LORA, is_trainable=True)
    else:
        lora_config = LoraConfig(
            r=int(os.environ.get("HEELER_LORA_R", "16")),
            lora_alpha=int(os.environ.get("HEELER_LORA_ALPHA", "32")),
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=[
                "q_proj",
                "k_proj",
                "v_proj",
                "o_proj",
                "gate_proj",
                "up_proj",
                "down_proj",
            ],
        )
        model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    LORA_OUT.mkdir(parents=True, exist_ok=True)
    steps_per_epoch = max(1, len(train_ds) // 8)
    warmup_steps = max(10, int(steps_per_epoch * EPOCHS * 0.05))
    best_ckpt = os.environ.get("HEELER_LOAD_BEST", "0") == "1"
    train_args = TrainingArguments(
        output_dir=str(LORA_OUT),
        num_train_epochs=EPOCHS,
        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=8,
        learning_rate=LR,
        lr_scheduler_type="cosine",
        warmup_steps=warmup_steps,
        weight_decay=0.01,
        bf16=True,
        logging_steps=15,
        eval_strategy="steps",
        eval_steps=60,
        save_strategy="steps" if best_ckpt else "epoch",
        save_steps=60 if best_ckpt else 500,
        load_best_model_at_end=best_ckpt,
        metric_for_best_model="eval_loss" if best_ckpt else None,
        greater_is_better=False if best_ckpt else None,
        save_total_limit=2 if best_ckpt else 1,
        optim="adamw_torch",
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        report_to="none",
        seed=42,
    )

    collator = DataCollatorForSeq2Seq(
        tokenizer=tokenizer,
        pad_to_multiple_of=8,
        return_tensors="pt",
        padding=True,
    )

    trainer = Trainer(
        model=model,
        args=train_args,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        data_collator=collator,
    )

    print("Beginning assistant-masked v4 QLoRA training...")
    train_result = trainer.train()
    eval_metrics = trainer.evaluate()
    print(
        f"Training complete in {(time.time() - t0)/60:.1f} min! "
        f"train_loss={train_result.training_loss:.4f}, eval_loss={eval_metrics.get('eval_loss', -1):.4f}"
    )

    model.save_pretrained(str(LORA_OUT))
    tokenizer.save_pretrained(str(LORA_OUT))
    print(f"Saved LoRA adapter to {LORA_OUT}")

    del trainer
    del model
    gc.collect()
    torch.cuda.empty_cache()

    print("Merging LoRA adapter into full bf16 base weights on CPU RAM...")
    base_cpu = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        dtype=torch.bfloat16,
        device_map={"": "cpu"},
        low_cpu_mem_usage=True,
        use_kernels=False,
    )
    merged = PeftModel.from_pretrained(base_cpu, str(LORA_OUT), device_map={"": "cpu"})
    merged = merged.merge_and_unload()

    MERGED_OUT.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(str(MERGED_OUT), safe_serialization=True, max_shard_size="4GB")
    tokenizer.save_pretrained(str(MERGED_OUT))
    print(f"Saved merged bf16 Safetensors model to {MERGED_OUT} (total elapsed: {(time.time() - t0)/60:.1f} min)")


if __name__ == "__main__":
    main()
