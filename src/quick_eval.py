"""
src/quick_eval.py — Phase 2 / Step 5

Quick post-training evaluation. Loads the pushed merged model from HF Hub,
runs it on N samples from the held-out eval split, and reports:

    - JSON parse success rate   (target: >= 95%)
    - Intent classification accuracy   (target: >= 88%)
    - 3 random side-by-side prompt → completion examples

This is the Phase 2 Checkpoint gate before moving to Phase 3 (Model Serving).
The full benchmark in Phase 9 expands this to 500 samples + base-model
comparison + GPT-3.5 baseline; for the Week 1 / Week 2 transition we just
want a fast 50-sample signal.

Run:
    python src/quick_eval.py            # 50 samples (default)
    python src/quick_eval.py --n 100    # more thorough
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path

import torch
from datasets import load_dataset
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")


def _extract_user_query(text: str) -> str:
    """Pull the customer query out of a [INST] ... [/INST] formatted row."""
    m = re.search(r"Customer Query:\s*(.+?)\s*\[/INST\]", text, flags=re.DOTALL)
    if m:
        return m.group(1).strip()
    # Fallback: everything between [INST] and [/INST] minus the SYS block.
    m = re.search(r"\[INST\](.+?)\[/INST\]", text, flags=re.DOTALL)
    if m:
        body = m.group(1)
        body = re.sub(r"<<SYS>>.*?<</SYS>>", "", body, flags=re.DOTALL)
        return body.strip()
    return text


def _extract_target(text: str) -> dict | None:
    """Pull the JSON target out of a training-format row (after [/INST])."""
    after = text.split("[/INST]", 1)[-1].rsplit("</s>", 1)[0].strip()
    try:
        return json.loads(after)
    except json.JSONDecodeError:
        return None


def _try_parse_json(raw: str) -> dict | None:
    """Best-effort JSON extraction from a raw model completion."""
    raw = raw.strip()
    # Sometimes the model wraps output in code fences.
    raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw, flags=re.IGNORECASE | re.DOTALL)
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        pass
    # Find the first {...} that parses.
    candidates = re.findall(r"\{.*?\}", raw, flags=re.DOTALL)
    for c in candidates:
        try:
            return json.loads(c)
        except json.JSONDecodeError:
            continue
    return None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=50, help="Number of eval samples (default: 50)")
    args = parser.parse_args()

    hf_username = os.environ.get("HF_USERNAME", "").strip()
    if not hf_username or hf_username.startswith("your-"):
        print("[FAIL] HF_USERNAME not set in .env")
        sys.exit(1)

    model_repo = f"{hf_username}/voiceops-mistral-customer-support"
    eval_repo = f"{hf_username}/voiceops-eval-data"

    print("=" * 70)
    print("Phase 2 / Step 5 — quick eval")
    print(f"Model:    {model_repo}")
    print(f"Eval:     {eval_repo}  (n={args.n})")
    print("=" * 70)

    # ── Load eval split ──────────────────────────────────────
    try:
        eval_ds = load_dataset(eval_repo, split="train")
    except Exception as e:  # noqa: BLE001
        print(f"[FAIL] could not load eval dataset: {e}")
        sys.exit(1)

    eval_ds = eval_ds.shuffle(seed=42).select(range(min(args.n, len(eval_ds))))
    print(f"Loaded {len(eval_ds)} eval rows.")

    # ── Load model in 4-bit for fast inference ───────────────
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    print("Loading fine-tuned model in 4-bit...")
    tokenizer = AutoTokenizer.from_pretrained(model_repo)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_repo, quantization_config=bnb, device_map="auto"
    )
    model.eval()

    SYSTEM_PROMPT = (
        "You are a customer support AI. Analyze the query and respond in JSON. "
        "Return: {intent, resolution_steps, escalate: bool, confidence: float}"
    )

    n_total = 0
    n_valid_json = 0
    n_correct_intent = 0
    examples_to_print = []

    for row in eval_ds:
        gold = _extract_target(row["text"])
        if gold is None:
            continue
        query = _extract_user_query(row["text"])

        prompt = (
            f"<s>[INST] <<SYS>>\n{SYSTEM_PROMPT}\n<</SYS>>\n\n"
            f"Customer Query: {query} [/INST] "
        )
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

        with torch.no_grad():
            out = model.generate(
                **inputs,
                max_new_tokens=256,
                do_sample=False,                  # greedy for eval reproducibility
                pad_token_id=tokenizer.eos_token_id,
            )
        completion = tokenizer.decode(
            out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True
        )

        n_total += 1
        parsed = _try_parse_json(completion)
        if parsed is not None:
            n_valid_json += 1
            if parsed.get("intent") == gold.get("intent"):
                n_correct_intent += 1

        if len(examples_to_print) < 3:
            examples_to_print.append((query, gold, completion, parsed))

    print("\n" + "=" * 70)
    print(f"Total samples evaluated:    {n_total}")
    print(
        f"Valid JSON parse rate:      {n_valid_json}/{n_total}  "
        f"= {100 * n_valid_json / max(n_total, 1):.1f}%   (target: >= 95%)"
    )
    print(
        f"Intent accuracy:            {n_correct_intent}/{n_total}  "
        f"= {100 * n_correct_intent / max(n_total, 1):.1f}%   (target: >= 88%)"
    )
    print("=" * 70)

    print("\nSample outputs (3 random):")
    for i, (query, gold, completion, parsed) in enumerate(examples_to_print, 1):
        print(f"\n[{i}] Query: {query[:120]}")
        print(f"    Gold intent: {gold.get('intent')}")
        if parsed is not None:
            print(f"    Pred intent: {parsed.get('intent')}    parse=ok")
        else:
            print(f"    Pred intent: <unparseable>")
            print(f"    Raw: {completion[:200]}")

    pass_json = (n_valid_json / max(n_total, 1)) >= 0.95
    pass_intent = (n_correct_intent / max(n_total, 1)) >= 0.88
    if pass_json and pass_intent:
        print("\nPhase 2 checkpoint PASSED. Proceed to Phase 3 (Model Serving).")
    else:
        print("\nPhase 2 checkpoint NOT PASSED. Likely causes:")
        if not pass_json:
            print("  - JSON parse rate low → check prompt format in scripts 02/03.")
        if not pass_intent:
            print("  - Intent accuracy low → re-train with more epochs or check W&B loss curve.")


if __name__ == "__main__":
    main()
