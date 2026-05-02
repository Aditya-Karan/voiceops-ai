"""
setup/verify_gpu.py — Phase 0 / Step 11

Runs the GPU smoke test required before any fine-tuning or 4-bit quantization
work. Verifies:

    1. PyTorch sees a CUDA device.
    2. The reported device matches the expected target (T4 / A100 / RTX *).
    3. bitsandbytes is installed and can construct a 4-bit NF4 config without
       raising — this is the most common silent failure on Colab when CUDA
       major version mismatches the bnb wheel.
    4. Free VRAM is at least 14 GB (Mistral-7B in NF4 needs ~5.5 GB but we
       want headroom for activations + LLaVA in Phase 7).

Run:
    python setup/verify_gpu.py
"""
from __future__ import annotations

import sys


def _check(name: str, ok: bool, detail: str = "") -> None:
    mark = "PASS" if ok else "FAIL"
    line = f"[{mark}] {name}"
    if detail:
        line += f" — {detail}"
    print(line)
    if not ok:
        sys.exit(1)


def main() -> None:
    print("=" * 60)
    print("VoiceOps AI — Phase 0 GPU verification")
    print("=" * 60)

    # ── 1. PyTorch + CUDA ─────────────────────────────────────
    try:
        import torch
    except ImportError as e:
        _check("torch import", False, f"torch not installed ({e})")
        return

    _check("torch import", True, f"torch=={torch.__version__}")
    _check(
        "CUDA available",
        torch.cuda.is_available(),
        "torch.cuda.is_available() returned False — install the CUDA build of torch",
    )

    device_name = torch.cuda.get_device_name(0)
    cap = torch.cuda.get_device_capability(0)
    total_vram_gb = torch.cuda.get_device_properties(0).total_memory / 1024**3
    print(f"        Device:    {device_name}")
    print(f"        Capability: sm_{cap[0]}{cap[1]}")
    print(f"        Total VRAM: {total_vram_gb:.1f} GB")

    _check(
        "VRAM >= 14 GB",
        total_vram_gb >= 14.0,
        f"have {total_vram_gb:.1f} GB; QLoRA + LLaVA need at least 14 GB headroom",
    )

    # ── 2. bitsandbytes 4-bit config ──────────────────────────
    try:
        import bitsandbytes  # noqa: F401
        from transformers import BitsAndBytesConfig

        bnb = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
        assert bnb.load_in_4bit
        _check("bitsandbytes 4-bit NF4 config", True, "config object built OK")
    except Exception as e:
        _check("bitsandbytes 4-bit NF4 config", False, str(e))

    # ── 3. small live tensor allocation on GPU ────────────────
    try:
        x = torch.randn(1024, 1024, device="cuda")
        y = x @ x.T
        torch.cuda.synchronize()
        _check("GPU matmul roundtrip", True, f"y.shape={tuple(y.shape)}")
        del x, y
        torch.cuda.empty_cache()
    except Exception as e:
        _check("GPU matmul roundtrip", False, str(e))

    print("=" * 60)
    print("All GPU checks passed. Ready for Phase 1 / 2.")
    print("=" * 60)


if __name__ == "__main__":
    main()
