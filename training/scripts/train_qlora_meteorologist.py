#!/usr/bin/env python3
"""
Level 2 (Part 2): 2-GPU QLoRA Fine-Tuning of the Arkansas Operational Meteorologist LLM.

Base model: Qwen/Qwen2.5-14B-Instruct (Apache 2.0, zero gated login required).
Hardware target: NVIDIA RTX 4080 16 GB + RTX 4070 Ti 12 GB (28 GB VRAM pool, bf16 Ada
Lovelace Tensor Cores, 4-bit NF4 QLoRA, assistant-only loss masking) + 62 GiB host RAM
for clean bf16 adapter merge.

Outputs:
  - LoRA adapter weights: `training/output/heeler-met-14b-lora/`
  - Merged bf16 Safetensors model ready for Ollama `create -q q4_K_M`:
    `training/models/heeler-met-14b-merged/`
"""

import gc
import json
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
TRAIN_JSONL = DATA_DIR / "arkansas_met_train.jsonl"
EVAL_JSONL = DATA_DIR / "arkansas_met_eval.jsonl"
LORA_OUT = Path(
    os.environ.get("HEELER_LORA_OUT", str(ROOT / "training" / "output" / "heeler-met-14b-lora"))
)
MERGED_OUT = Path(
    os.environ.get("HEELER_MERGED_OUT", str(ROOT / "training" / "models" / "heeler-met-14b-merged"))
)

BASE_MODEL = os.environ.get("HEELER_BASE_MODEL", "Qwen/Qwen2.5-14B-Instruct")
MAX_LEN = int(os.environ.get("HEELER_MAX_LEN", "768"))


def main():
    t0 = time.time()
    assert torch.cuda.is_available(), "CUDA GPU is required for QLoRA fine-tuning!"
    dev_count = torch.cuda.device_count()
    gpu_desc = ", ".join(
        f"{torch.cuda.get_device_name(i)} ({torch.cuda.get_device_properties(i).total_memory / (1024**3):.1f} GB)"
        for i in range(dev_count)
    )
    print(f"Starting Arkansas Meteorologist QLoRA fine-tuning on {dev_count} GPU(s): {gpu_desc}")
    print(f"Base model: {BASE_MODEL}")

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
        """Tokenizes ChatML conversation and masks system+user tokens (-100) so loss trains strictly on meteorologist output."""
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
        prompt_len = min(len(prompt_ids), len(input_ids))
        labels = [-100] * prompt_len + input_ids[prompt_len:]
        # Ensure at least some assistant tokens remain if truncated
        if all(x == -100 for x in labels):
            labels = input_ids.copy()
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

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )

    print("Loading 4-bit quantized base model across available GPUs...")
    max_mem = {0: "10GiB", 1: "10GiB"} if dev_count >= 2 else None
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
    if dev_count == 1 and torch.cuda.get_device_properties(0).total_memory < 10 * (1024**3):
        # Keep embed_tokens & lm_head in native Ada bf16 on 8 GB GPUs (avoids +2.03 GiB fp32 spike!)
        for p in model.parameters():
            p.requires_grad = False
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
    else:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)

    lora_config = LoraConfig(
        r=16,
        lora_alpha=32,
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
    train_args = TrainingArguments(
        output_dir=str(LORA_OUT),
        num_train_epochs=1,
        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=8,
        learning_rate=8e-5,
        lr_scheduler_type="cosine",
        warmup_steps=10,
        weight_decay=0.01,
        bf16=True,
        logging_steps=10,
        eval_strategy="steps",
        eval_steps=40,
        save_strategy="epoch",
        save_total_limit=1,
        optim="paged_adamw_8bit",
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

    print("Beginning 2-GPU assistant-masked QLoRA training...")
    train_result = trainer.train()
    eval_metrics = trainer.evaluate()
    print(
        f"Training complete in {(time.time() - t0)/60:.1f} min! "
        f"train_loss={train_result.training_loss:.4f}, eval_loss={eval_metrics.get('eval_loss', -1):.4f}"
    )

    model.save_pretrained(str(LORA_OUT))
    tokenizer.save_pretrained(str(LORA_OUT))
    print(f"Saved LoRA adapter to {LORA_OUT}")

    # Free GPU memory completely before merging on CPU RAM (62 GiB available)
    del trainer
    del model
    gc.collect()
    torch.cuda.empty_cache()

    print("Merging LoRA adapter into full bf16 base weights on CPU RAM for Ollama GGUF quantization...")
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
