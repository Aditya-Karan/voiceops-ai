"""
data_prep/02_format_bitext.py — Phase 1 / Step 2

Converts the Bitext Customer Support dataset into Mistral-7B-Instruct's
expected instruction-tuning format. Each row becomes a single `text` field
following:

    <s>[INST] <<SYS>>
    You are a customer support AI. Analyze the query and respond in JSON.
    Return: {intent, resolution_steps, escalate: bool, confidence: float}
    <</SYS>>

    Customer Query: <instruction> [/INST] {
      "intent": "<intent>",
      "resolution_steps": ["<response>"],
      "escalate": false,
      "confidence": 0.91
    } </s>

The `intent` field is taken verbatim from Bitext's labeled `intent` column
(27 distinct labels — refund, cancel_order, change_order, contact_human_agent,
delivery_options, ...). `confidence` is fixed at 0.91 — at training time we
want the model to learn to emit a calibrated-looking confidence; the actual
runtime confidence will be replaced by the model's own learned distribution.

A 90 / 10 train / eval split is saved to disk with `seed=42`. The eval split
is the held-out benchmark referenced by Phase 9 (target: 88 %+ intent accuracy,
95 %+ JSON parse rate).

Run:
    python data_prep/02_format_bitext.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from datasets import load_dataset

# Where to cache formatted splits before pushing to HF Hub in step 05.
CACHE_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

BITEXT_REPO = "bitext/Bitext-customer-support-llm-chatbot-training-dataset"

SYSTEM_PROMPT = (
    "You are a customer support AI. Analyze the query and respond in JSON. "
    "Return: {intent, resolution_steps, escalate: bool, confidence: float}"
)


def format_instruction(example: dict) -> dict:
    """Wrap one Bitext row in Mistral's [INST] format with a JSON target.

    Bitext columns of interest:
        - instruction : the customer's natural-language query
        - response    : the canonical agent reply
        - intent      : one of 27 labeled intents
        - category    : higher-level category (unused here)

    The JSON target is constructed via json.dumps so embedded quotes / newlines
    in the response field don't break the formatting.
    """
    target_obj = {
        "intent": example["intent"],
        "resolution_steps": [example["response"]],
        "escalate": False,
        "confidence": 0.91,
    }
    target_json = json.dumps(target_obj, ensure_ascii=False)

    text = (
        f"<s>[INST] <<SYS>>\n{SYSTEM_PROMPT}\n<</SYS>>\n\n"
        f"Customer Query: {example['instruction']} [/INST] {target_json} </s>"
    )
    return {"text": text, "intent": example["intent"]}  # keep intent for eval stratification


def main() -> None:
    print("=" * 70)
    print("Phase 1 / Step 2 — formatting Bitext for Mistral [INST] training")
    print("=" * 70)

    raw = load_dataset(BITEXT_REPO)
    train = raw["train"]
    print(f"Loaded {len(train):,} raw Bitext rows; columns={list(train.column_names)}")

    # Map the formatting function over the entire dataset and drop original
    # columns to keep the saved artifact small.
    formatted = train.map(
        format_instruction,
        remove_columns=[c for c in train.column_names if c not in {"intent"}],
        desc="Formatting Bitext as <s>[INST] ... [/INST] ... </s>",
    )

    # Sanity-check: render and parse the JSON target of a few samples.
    print("\nSample sanity check (3 random rows):")
    sample_indices = [0, len(formatted) // 2, len(formatted) - 1]
    for i in sample_indices:
        text = formatted[i]["text"]
        try:
            target = text.split("[/INST]")[-1].rsplit("</s>", 1)[0].strip()
            parsed = json.loads(target)
            assert {"intent", "resolution_steps", "escalate", "confidence"} <= parsed.keys()
            print(f"  row {i:>5}: intent={parsed['intent']:<35} parsed_ok=True")
        except Exception as e:
            print(f"  row {i:>5}: PARSE FAILED — {e}")
            print(f"           text={text[:200]}...")
            sys.exit(1)

    # 90/10 split for train / held-out eval.
    splits = formatted.train_test_split(test_size=0.1, seed=42, stratify_by_column="intent")
    print(
        f"\nStratified split:  train={len(splits['train']):,}  "
        f"eval={len(splits['test']):,}  (seed=42, stratify=intent)"
    )

    train_path = CACHE_DIR / "bitext_formatted_train"
    eval_path = CACHE_DIR / "bitext_formatted_eval"
    splits["train"].save_to_disk(str(train_path))
    splits["test"].save_to_disk(str(eval_path))
    print(f"Saved train split to: {train_path}")
    print(f"Saved eval  split to: {eval_path}")

    print("\n" + "=" * 70)
    print("Done. Next:  python data_prep/03_format_multiwoz.py")
    print("=" * 70)


if __name__ == "__main__":
    main()
