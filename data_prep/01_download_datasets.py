"""
data_prep/01_download_datasets.py — Phase 1 / Step 1

Pulls the three primary text datasets used in fine-tuning and RAG:

    1. Bitext Customer Support LLM dataset         — 26K samples, 27 intents
       → bitext/Bitext-customer-support-llm-chatbot-training-dataset
    2. MultiWOZ 2.2                                 — multi-domain dialogues
       → multi_woz_v22
    3. Customer Support on Twitter                  — supplemental RAG data
       → shahrukhx01/customer-support-on-twitter

Datasets are cached by the `datasets` library under ~/.cache/huggingface; this
script prints sizes + column schema so we can confirm shape before formatting
in step 02.

Run:
    python data_prep/01_download_datasets.py
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

from dotenv import load_dotenv

# Ensure project root .env is loaded (HF_TOKEN may be needed for gated mirrors).
load_dotenv(Path(__file__).resolve().parent.parent / ".env")

from datasets import load_dataset, DatasetDict  # noqa: E402


# ── Sources ────────────────────────────────────────────────
DATASETS = {
    "bitext": "bitext/Bitext-customer-support-llm-chatbot-training-dataset",
    "multiwoz": "multi_woz_v22",
    "twitter_support": "shahrukhx01/customer-support-on-twitter",
}


def _summarize(name: str, ds) -> None:
    print(f"\n── {name}  ({DATASETS[name]}) " + "─" * (40 - len(name)))
    if isinstance(ds, DatasetDict):
        for split_name, split in ds.items():
            print(f"  split: {split_name:<12} rows={len(split):>7,}  cols={list(split.column_names)}")
        any_split = next(iter(ds.values()))
        print("  sample[0]:")
        for k, v in any_split[0].items():
            preview = str(v).replace("\n", " ")
            if len(preview) > 100:
                preview = preview[:97] + "..."
            print(f"     {k}: {preview}")
    else:
        print(f"  rows={len(ds):,}  cols={list(ds.column_names)}")


def main() -> None:
    print("=" * 70)
    print("Phase 1 / Step 1 — downloading source datasets")
    print("=" * 70)

    failures = []

    # ── Bitext ────────────────────────────────────────────
    try:
        bitext = load_dataset(DATASETS["bitext"])
        _summarize("bitext", bitext)
    except Exception as e:
        failures.append(("bitext", e))
        print(f"\n[FAIL] bitext download failed: {e}")

    # ── MultiWOZ ──────────────────────────────────────────
    try:
        # Some HF mirrors require trust_remote_code=True for v22's loader script.
        multiwoz = load_dataset(DATASETS["multiwoz"], trust_remote_code=True)
        _summarize("multiwoz", multiwoz)
    except Exception as e:
        failures.append(("multiwoz", e))
        print(f"\n[FAIL] multiwoz download failed: {e}")
        print("       If this is a 'trust_remote_code' error, accept the prompt with")
        print("       HF_DATASETS_TRUST_REMOTE_CODE=1 in your environment.")

    # ── Twitter support ───────────────────────────────────
    try:
        twitter = load_dataset(DATASETS["twitter_support"])
        _summarize("twitter_support", twitter)
    except Exception as e:
        failures.append(("twitter_support", e))
        print(f"\n[FAIL] twitter_support download failed: {e}")

    print("\n" + "=" * 70)
    if failures:
        print(f"Done with {len(failures)} failure(s):")
        for name, e in failures:
            print(f"  - {name}: {type(e).__name__}: {e}")
        print("Bitext is the only Phase 2 hard dependency — if the others failed")
        print("you can still proceed to step 02 with reduced data variety.")
        sys.exit(1 if any(name == "bitext" for name, _ in failures) else 0)

    print("All three datasets cached locally. Proceed to:")
    print("  python data_prep/02_format_bitext.py")
    print("=" * 70)


if __name__ == "__main__":
    main()
