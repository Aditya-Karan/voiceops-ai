"""
data_prep/03_format_multiwoz.py — Phase 1 / Step 3

Formats MultiWOZ 2.2 dialogues as instruction-tuning pairs that teach Mistral
explicit dialogue-state tracking. We:

    1. Filter to the three customer-support-relevant domains:
       hotel, restaurant, taxi.
    2. For each dialogue, walk the turns and emit one instruction pair per
       USER turn that has an associated `frames` belief state.
    3. The prompt shows the conversation history so far; the target is the
       JSON-serialized slot/value pairs derived from the belief state.

Output schema (per row):
    {
      "text": "<s>[INST] <history> [/INST] {<slot:value json>} </s>",
      "domain": "hotel" | "restaurant" | "taxi"
    }

The MultiWOZ 2.2 schema on HuggingFace is non-trivial — `frames` is a list of
per-domain frames with a `state` containing `slot_values` (a dict of slot -> list
of canonical values). We pick the latest frame per turn whose service is in our
allow-list.

Run:
    python data_prep/03_format_multiwoz.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from datasets import Dataset, load_dataset

CACHE_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

KEEP_DOMAINS = {"hotel", "restaurant", "taxi"}

SYSTEM_PROMPT = (
    "You are a customer support AI. Track the conversation state and return "
    "the current slot values as a JSON object."
)


def _flatten_slot_values(slot_values: dict) -> dict:
    """Convert MultiWOZ 2.2's slot_values (dict[slot, list[str]]) -> dict[slot, str]."""
    out = {}
    for slot, values in slot_values.items():
        if not values:
            continue
        # MultiWOZ stores accepted variants; pick the first canonical form.
        out[slot] = values[0]
    return out


def _format_dialogue(dialogue: dict) -> list[dict]:
    """Produce zero or more instruction pairs from one MultiWOZ dialogue.

    The schema we walk:
      dialogue["services"]      -> list[str]   (domains active in this dialogue)
      dialogue["turns"]         -> dict of parallel lists (HF wraps Sequence-of-Struct
                                   into a Struct-of-Sequences). Keys we use:
            "speaker"           -> list[int]   (0=user, 1=system)
            "utterance"         -> list[str]
            "frames"            -> list[dict]  (per-turn frames; each is itself
                                   a dict-of-lists keyed on "service" / "state")
    """
    services = set(dialogue.get("services", []))
    if not (services & KEEP_DOMAINS):
        return []

    turns = dialogue["turns"]
    n = len(turns["speaker"])

    pairs: list[dict] = []
    history_lines: list[str] = []

    for i in range(n):
        speaker = turns["speaker"][i]
        utterance = turns["utterance"][i]
        role = "User" if speaker == 0 else "System"
        history_lines.append(f"{role}: {utterance}")

        # Only emit a pair on user turns that have a usable belief state.
        if speaker != 0:
            continue

        frames = turns["frames"][i]
        if not frames:
            continue

        services_this_turn = frames.get("service", [])
        states_this_turn = frames.get("state", [])
        # Pick the latest in-domain frame (same convention used in the
        # MultiWOZ DST literature when multiple frames exist).
        chosen_state = None
        chosen_service = None
        for svc, st in zip(services_this_turn, states_this_turn):
            if svc in KEEP_DOMAINS:
                chosen_service = svc
                chosen_state = st
        if chosen_state is None:
            continue

        slot_values = chosen_state.get("slot_values", {})
        flat = _flatten_slot_values(slot_values)
        if not flat:
            continue  # no committed slots yet — skip rather than emit empty target

        history_text = "\n".join(history_lines)
        target_json = json.dumps(flat, ensure_ascii=False)

        text = (
            f"<s>[INST] <<SYS>>\n{SYSTEM_PROMPT}\n<</SYS>>\n\n"
            f"Conversation:\n{history_text}\n\n"
            f"What are the current slot values? [/INST] {target_json} </s>"
        )
        pairs.append({"text": text, "domain": chosen_service})

    return pairs


def main() -> None:
    print("=" * 70)
    print("Phase 1 / Step 3 — formatting MultiWOZ 2.2 for dialogue state tracking")
    print("=" * 70)

    try:
        ds = load_dataset("multi_woz_v22", trust_remote_code=True)
    except Exception as e:
        print(f"[FAIL] could not load multi_woz_v22: {e}")
        print("       Skipping MultiWOZ — Bitext alone is sufficient for Phase 2 baseline.")
        sys.exit(0)

    train = ds["train"]
    print(f"Loaded {len(train):,} MultiWOZ dialogues; columns={list(train.column_names)}")

    rows: list[dict] = []
    skipped = 0
    for dlg in train:
        try:
            new_pairs = _format_dialogue(dlg)
            if new_pairs:
                rows.extend(new_pairs)
            else:
                skipped += 1
        except Exception as e:  # noqa: BLE001
            skipped += 1
            if skipped <= 3:
                print(f"  warn: skipping dialogue due to {type(e).__name__}: {e}")

    print(
        f"Formatted {len(rows):,} instruction pairs "
        f"(skipped {skipped:,} dialogues with no in-domain belief state)"
    )

    if not rows:
        print("[FAIL] zero rows produced — MultiWOZ 2.2 schema may have changed.")
        sys.exit(1)

    formatted = Dataset.from_list(rows)
    domain_counts = {d: 0 for d in KEEP_DOMAINS}
    for r in rows:
        domain_counts[r["domain"]] = domain_counts.get(r["domain"], 0) + 1
    print(f"Per-domain row counts: {domain_counts}")

    # Inspect one sample.
    print("\nSample row (truncated):")
    sample_text = formatted[0]["text"]
    print(sample_text[:600] + ("..." if len(sample_text) > 600 else ""))

    # Save (no train/test split here — combined with Bitext in step 05 first,
    # then the final combined dataset is split).
    out_path = CACHE_DIR / "multiwoz_formatted"
    formatted.save_to_disk(str(out_path))
    print(f"\nSaved to: {out_path}")
    print("\n" + "=" * 70)
    print("Done. Next:  python data_prep/04_scrape_faqs.py")
    print("=" * 70)


if __name__ == "__main__":
    main()
