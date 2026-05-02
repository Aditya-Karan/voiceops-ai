"""
data_prep/05_combine_and_push.py — Phase 1 / Step 4 (final action)

Loads the formatted splits saved by scripts 02 and 03, concatenates them,
shuffles with seed=42, and pushes two dataset repositories to HuggingFace Hub:

    1. {HF_USERNAME}/voiceops-finetune-data    — combined train split
       (Bitext-train + MultiWOZ); used by Phase 2 SFTTrainer.
    2. {HF_USERNAME}/voiceops-eval-data        — Bitext held-out eval split
       (the 10 % stratified hold-out from script 02); used in Phase 9
       to compute intent accuracy + JSON parse rate vs the base model.

A dataset card (README.md on the dataset repo) is generated documenting
sources, formatting approach, sample counts, and intended use — required
by Phase 1 Step 4 sub-step 4.

Run:
    python data_prep/05_combine_and_push.py
"""
from __future__ import annotations

import os
import sys
from pathlib import Path
from textwrap import dedent

from datasets import concatenate_datasets, load_from_disk
from dotenv import load_dotenv
from huggingface_hub import HfApi, login

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

CACHE_DIR = ROOT / "data" / "raw"
BITEXT_TRAIN_PATH = CACHE_DIR / "bitext_formatted_train"
BITEXT_EVAL_PATH = CACHE_DIR / "bitext_formatted_eval"
MULTIWOZ_PATH = CACHE_DIR / "multiwoz_formatted"


def _require_env(name: str) -> str:
    val = os.environ.get(name, "").strip()
    if not val or val.startswith(("hf_xxxx", "your-")):
        print(f"[FAIL] {name} missing or placeholder in .env")
        sys.exit(1)
    return val


def _make_dataset_card(username: str, n_train: int, n_multiwoz: int, n_bitext: int) -> str:
    return dedent(f"""\
        ---
        language:
        - en
        license: cc-by-4.0
        task_categories:
        - text-generation
        tags:
        - customer-support
        - intent-classification
        - dialogue-state-tracking
        - mistral
        - instruction-tuning
        size_categories:
        - 10K<n<100K
        ---

        # VoiceOps AI — Fine-tuning Dataset

        Combined instruction-tuning dataset for the VoiceOps AI multimodal customer
        intelligence platform. Each row is a single `text` field formatted in
        Mistral-7B-Instruct's expected `<s>[INST] ... [/INST] ... </s>` schema with
        a structured JSON target.

        ## Sources

        | Source | Rows | Purpose |
        |--------|------|---------|
        | `bitext/Bitext-customer-support-llm-chatbot-training-dataset` (train split, 90%) | {n_bitext:,} | Intent classification + JSON resolution generation across 27 customer-support intents. |
        | `multi_woz_v22` (hotel / restaurant / taxi domains) | {n_multiwoz:,} | Dialogue state tracking — teaches the model to track slot values across multi-turn conversations. |
        | **Total (shuffled, seed=42)** | **{n_train:,}** | |

        ## Format

        Every row has the following structure (Bitext example):

        ```
        <s>[INST] <<SYS>>
        You are a customer support AI. Analyze the query and respond in JSON.
        Return: {{intent, resolution_steps, escalate: bool, confidence: float}}
        <</SYS>>

        Customer Query: I need to cancel my order [/INST] {{"intent": "cancel_order", "resolution_steps": ["..."], "escalate": false, "confidence": 0.91}} </s>
        ```

        MultiWOZ rows replace the customer-query block with a multi-turn conversation
        history and ask for the current slot/value JSON.

        ## Eval split

        A separate stratified 10% hold-out (Bitext only) lives at
        `{username}/voiceops-eval-data` and is used by Phase 9 to compute:
        - intent classification accuracy (target: 88%+)
        - JSON parse success rate (target: 95%+)

        ## Intended Use

        Supervised fine-tuning of Mistral-7B-Instruct-v0.2 with QLoRA (4-bit NF4,
        rank-16 LoRA on attention + MLP layers). Not intended as a general-purpose
        customer support corpus; the JSON schema and intent label set are
        project-specific.

        ## Limitations

        - English only.
        - Bitext intents are synthetic but human-validated; MultiWOZ slot values
          are real-world but limited to three Cambridge-area service domains.
        - The fixed `confidence: 0.91` value during training is a placeholder; the
          fine-tuned model learns to produce its own distribution at inference time.
    """)


def main() -> None:
    print("=" * 70)
    print("Phase 1 / Step 4 — combine + push to HuggingFace Hub")
    print("=" * 70)

    hf_token = _require_env("HF_TOKEN")
    hf_username = _require_env("HF_USERNAME")
    login(token=hf_token, add_to_git_credential=False)

    # ── Load formatted splits ────────────────────────────
    if not BITEXT_TRAIN_PATH.exists():
        print(f"[FAIL] missing {BITEXT_TRAIN_PATH} — run script 02 first.")
        sys.exit(1)
    bitext_train = load_from_disk(str(BITEXT_TRAIN_PATH))
    bitext_eval = load_from_disk(str(BITEXT_EVAL_PATH))
    print(f"Loaded Bitext train: {len(bitext_train):,} rows")
    print(f"Loaded Bitext eval : {len(bitext_eval):,} rows")

    if MULTIWOZ_PATH.exists():
        multiwoz = load_from_disk(str(MULTIWOZ_PATH))
        print(f"Loaded MultiWOZ    : {len(multiwoz):,} rows")
    else:
        print("MultiWOZ split not found — proceeding with Bitext-only training data.")
        multiwoz = None

    # ── Combine ──────────────────────────────────────────
    # Both datasets must expose the same primary column ('text'). Drop any
    # auxiliary columns before concat so the schemas align.
    bitext_train_text = bitext_train.remove_columns(
        [c for c in bitext_train.column_names if c != "text"]
    )

    if multiwoz is not None:
        multiwoz_text = multiwoz.remove_columns(
            [c for c in multiwoz.column_names if c != "text"]
        )
        combined = concatenate_datasets([bitext_train_text, multiwoz_text])
    else:
        combined = bitext_train_text

    combined = combined.shuffle(seed=42)
    print(f"\nCombined + shuffled: {len(combined):,} rows  (seed=42)")

    # ── Push train ───────────────────────────────────────
    train_repo = f"{hf_username}/voiceops-finetune-data"
    print(f"\nPushing train split to:  {train_repo}")
    combined.push_to_hub(train_repo, private=False)

    # ── Push eval ────────────────────────────────────────
    eval_repo = f"{hf_username}/voiceops-eval-data"
    print(f"Pushing eval  split to:  {eval_repo}")
    bitext_eval.push_to_hub(eval_repo, private=False)

    # ── Upload dataset card to the train repo ────────────
    n_multiwoz = len(multiwoz) if multiwoz is not None else 0
    card = _make_dataset_card(
        username=hf_username,
        n_train=len(combined),
        n_multiwoz=n_multiwoz,
        n_bitext=len(bitext_train_text),
    )
    api = HfApi()
    api.upload_file(
        path_or_fileobj=card.encode("utf-8"),
        path_in_repo="README.md",
        repo_id=train_repo,
        repo_type="dataset",
        commit_message="docs: dataset card",
    )
    print("Uploaded dataset card to train repo.")

    print("\n" + "=" * 70)
    print(f"Phase 1 checkpoint hit. Verify in the browser:")
    print(f"  https://huggingface.co/datasets/{train_repo}")
    print(f"  https://huggingface.co/datasets/{eval_repo}")
    print("Click the 'Dataset Viewer' tab and inspect 5+ rows manually.")
    print("=" * 70)


if __name__ == "__main__":
    main()
