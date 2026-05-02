"""
setup/hf_login.py — Phase 0 / Steps 5, 8, 9

Authenticates with HuggingFace Hub and Weights & Biases using credentials from
the local .env file (loaded via python-dotenv). Does not embed secrets in
code — secrets are read at runtime from environment variables only.

The HF token must have write permission so we can push the formatted dataset
to the Hub in Phase 1 Step 4 and the merged Mistral checkpoint in Phase 2
Step 4.

Run:
    python setup/hf_login.py
"""
from __future__ import annotations

import os
import sys
from pathlib import Path


def _load_env() -> None:
    """Load .env from the project root (parent of this file's directory)."""
    try:
        from dotenv import load_dotenv
    except ImportError:
        print("[FAIL] python-dotenv not installed — run pip install -r requirements.txt")
        sys.exit(1)

    project_root = Path(__file__).resolve().parent.parent
    env_path = project_root / ".env"
    if not env_path.exists():
        print(f"[FAIL] .env not found at {env_path}")
        print("       Copy .env.example to .env and fill in HF_TOKEN + WANDB_API_KEY.")
        sys.exit(1)

    load_dotenv(env_path)
    print(f"[ OK ] Loaded environment from {env_path}")


def _hf_login() -> None:
    token = os.environ.get("HF_TOKEN", "").strip()
    if not token or token.startswith("hf_xxxx"):
        print("[FAIL] HF_TOKEN missing or still set to placeholder in .env")
        sys.exit(1)

    from huggingface_hub import HfApi, login

    login(token=token, add_to_git_credential=False)
    api = HfApi()
    user = api.whoami()
    username_actual = user["name"]
    username_env = os.environ.get("HF_USERNAME", "").strip()

    print(f"[ OK ] HuggingFace login OK — authenticated as '{username_actual}'")

    if username_env and username_env != username_actual:
        print(
            f"[WARN] HF_USERNAME in .env is '{username_env}' but token belongs to "
            f"'{username_actual}'. Update HF_USERNAME to match before pushing datasets."
        )


def _wandb_login() -> None:
    key = os.environ.get("WANDB_API_KEY", "").strip()
    if not key or key.startswith("xxxx"):
        print("[WARN] WANDB_API_KEY missing — training in Phase 2 will not log to W&B.")
        return

    try:
        import wandb
    except ImportError:
        print("[WARN] wandb not installed — skipping login.")
        return

    ok = wandb.login(key=key, relogin=True, verify=True)
    project = os.environ.get("WANDB_PROJECT", "voiceops-ai")
    if ok:
        print(f"[ OK ] W&B login OK — project will log to '{project}'")
    else:
        print("[WARN] W&B login failed — verify the key at https://wandb.ai/settings")


def main() -> None:
    print("=" * 60)
    print("VoiceOps AI — Phase 0 authentication")
    print("=" * 60)
    _load_env()
    _hf_login()
    _wandb_login()
    print("=" * 60)
    print("Authentication complete.")
    print("=" * 60)


if __name__ == "__main__":
    main()
