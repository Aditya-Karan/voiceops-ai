"""
src/fine_tune_mistral.py — Phase 2 / Steps 1–4

QLoRA fine-tunes Mistral-7B-Instruct-v0.2 on the combined VoiceOps dataset
pushed by `data_prep/05_combine_and_push.py`. Configuration mirrors the
spec in the project doc Section 03:

    - 4-bit NF4 quantization with double-quant, bf16 compute dtype
    - LoRA rank=16, alpha=32, dropout=0.05 on all attention + MLP projections
    - 3 epochs, per-device batch=4, grad-accum=4 (effective batch size = 16)
    - paged_adamw_8bit optimizer, cosine LR schedule, 3% warmup, lr=2e-4
    - SFTTrainer with packing=True (combines short examples → ~2x speedup)

Usage:
    # Days 5-7 — dry run: 10 steps, verifies the whole pipeline end-to-end.
    python src/fine_tune_mistral.py --dry-run

    # Day 8 — full run (3 epochs, ~3-4 hours on T4).
    python src/fine_tune_mistral.py

    # Day 8 (after training succeeds) — merge adapter and push to HF Hub.
    python src/fine_tune_mistral.py --merge-and-push
"""
from __future__ import annotations

import argparse
import gc
import os
import sys
from pathlib import Path

import torch
from datasets import load_dataset
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

BASE_MODEL_ID = "mistralai/Mistral-7B-Instruct-v0.2"
ADAPTER_DIR = ROOT / "voiceops-adapter"
MERGED_DIR = ROOT / "voiceops-merged-model"
TRAIN_OUTPUT_DIR = ROOT / "voiceops-mistral-finetuned"


def _require_env(name: str) -> str:
    val = os.environ.get(name, "").strip()
    if not val or val.startswith(("hf_xxxx", "your-")):
        print(f"[FAIL] {name} missing or placeholder in .env")
        sys.exit(1)
    return val


# ────────────────────────────────────────────────────────────
# 1. TRAINING (Phase 2 Steps 1–3)
# ────────────────────────────────────────────────────────────
def train(dry_run: bool = False) -> None:
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        BitsAndBytesConfig,
    )
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from trl import SFTTrainer, SFTConfig  # SFTConfig is TRL 0.10's TrainingArguments

    hf_username = _require_env("HF_USERNAME")
    dataset_repo = f"{hf_username}/voiceops-finetune-data"

    # ── Quantization config (4-bit NF4 + double quant + bf16 compute) ──
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
    )

    # ── Tokenizer (right-pad with EOS for SFT) ────────────────
    print(f"Loading tokenizer: {BASE_MODEL_ID}")
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_ID)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    # ── Base model in 4-bit ──────────────────────────────────
    print(f"Loading base model in 4-bit (this downloads ~14GB on first run)")
    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_ID,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True,
    )
    model = prepare_model_for_kbit_training(model)

    # ── LoRA on all attention + MLP projections ──────────────
    lora_config = LoraConfig(
        r=16,
        lora_alpha=32,
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()
    # Expected: trainable params: ~83.9M  ||  all params: ~3.83B  ||  ~2.19%

    # ── Dataset ──────────────────────────────────────────────
    print(f"Loading dataset: {dataset_repo}")
    train_ds = load_dataset(dataset_repo, split="train")
    print(f"Train rows: {len(train_ds):,}")

    # ── Training args ────────────────────────────────────────
    if dry_run:
        # 10-step sanity check — verifies tokenization, gradient flow, optimizer
        # state, and W&B logging without committing to a 3-hour run.
        sft_args = SFTConfig(
            output_dir=str(TRAIN_OUTPUT_DIR / "_dryrun"),
            max_steps=10,
            per_device_train_batch_size=2,
            gradient_accumulation_steps=2,
            warmup_steps=2,
            learning_rate=2e-4,
            fp16=True,
            logging_steps=1,
            save_strategy="no",
            optim="paged_adamw_8bit",
            lr_scheduler_type="cosine",
            report_to="none",
            dataset_text_field="text",
            max_seq_length=1024,    # smaller for dry-run speed
            packing=True,
        )
        print("\n*** DRY-RUN MODE — 10 steps, no save, no W&B. ***\n")
    else:
        sft_args = SFTConfig(
            output_dir=str(TRAIN_OUTPUT_DIR),
            num_train_epochs=3,
            per_device_train_batch_size=4,
            gradient_accumulation_steps=4,         # effective batch = 16
            warmup_ratio=0.03,
            learning_rate=2e-4,
            fp16=True,
            logging_steps=10,
            save_strategy="epoch",
            optim="paged_adamw_8bit",
            lr_scheduler_type="cosine",
            report_to="wandb",
            dataset_text_field="text",
            max_seq_length=2048,
            packing=True,
        )

    # ── Trainer ──────────────────────────────────────────────
    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=train_ds,
        args=sft_args,
    )

    print("Starting training...")
    trainer.train()

    if dry_run:
        print("\nDry-run complete. Inspect the loss values above:")
        print("  - Loss at step 1 should be in the 1.5–3.0 range.")
        print("  - Loss should drop noticeably across the 10 steps.")
        print("  - If loss is NaN or stuck above 4.0, your prompt format is wrong.")
        print("Run without --dry-run to start the full 3-epoch training.")
        return

    # ── Save adapter (Phase 2 Step 4 sub-step 1) ─────────────
    print(f"\nSaving LoRA adapter (~150 MB) to {ADAPTER_DIR}")
    trainer.model.save_pretrained(str(ADAPTER_DIR))
    tokenizer.save_pretrained(str(ADAPTER_DIR))
    print("Adapter saved. Run with --merge-and-push next.")


# ────────────────────────────────────────────────────────────
# 2. MERGE + PUSH (Phase 2 Step 4 sub-steps 2–6)
# ────────────────────────────────────────────────────────────
def merge_and_push() -> None:
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel

    if not ADAPTER_DIR.exists():
        print(f"[FAIL] adapter not found at {ADAPTER_DIR}. Train first.")
        sys.exit(1)

    hf_username = _require_env("HF_USERNAME")
    target_repo = f"{hf_username}/voiceops-mistral-customer-support"

    # Free any GPU memory left from training before reloading the base model
    # in bf16 (no quantization this time — we want full-precision merge).
    gc.collect()
    torch.cuda.empty_cache()

    print(f"Reloading base model in bf16: {BASE_MODEL_ID}")
    base = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_ID,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )
    print(f"Loading adapter from {ADAPTER_DIR}")
    merged = PeftModel.from_pretrained(base, str(ADAPTER_DIR))

    print("Merging adapter into base weights (merge_and_unload)...")
    merged = merged.merge_and_unload()

    print(f"Saving merged model to {MERGED_DIR}")
    merged.save_pretrained(str(MERGED_DIR))
    tokenizer = AutoTokenizer.from_pretrained(str(ADAPTER_DIR))
    tokenizer.save_pretrained(str(MERGED_DIR))

    print(f"Pushing merged model to {target_repo} (will take 10-15 minutes)")
    merged.push_to_hub(target_repo)
    tokenizer.push_to_hub(target_repo)
    print(f"\nDone. Model live at: https://huggingface.co/{target_repo}")
    print("Phase 2 checkpoint reached. Proceed to:")
    print("  python src/quick_eval.py")


# ────────────────────────────────────────────────────────────
# 3. CLI
# ────────────────────────────────────────────────────────────
def main() -> None:
    parser = argparse.ArgumentParser(description="VoiceOps AI — QLoRA fine-tuning")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run 10 training steps as a sanity check (Days 5-7 of Week 1).",
    )
    parser.add_argument(
        "--merge-and-push",
        action="store_true",
        help="Merge the saved LoRA adapter into the base model and push to HF Hub.",
    )
    args = parser.parse_args()

    if args.merge_and_push:
        merge_and_push()
    else:
        train(dry_run=args.dry_run)


if __name__ == "__main__":
    main()
