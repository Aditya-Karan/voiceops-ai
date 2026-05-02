# VoiceOps AI

Multimodal Customer Intelligence Platform — a production-grade trimodal (audio + text + image) customer support automation system. Mirrors the product stack of Observe.AI, Flipkart's customer support AI division, and NVIDIA's conversational AI group.

## Architecture (target end-state)

- **Fine-tuned Mistral-7B-Instruct-v0.2** with QLoRA (4-bit NF4, rank-16 LoRA on attention + MLP) for intent classification + structured JSON resolution generation.
- **LangGraph 5-agent StateGraph**: Transcription → Emotion → Intent-RAG → Resolution / Escalation → QA Scorecard, with conditional routing and `MemorySaver` checkpointing.
- **ChromaDB RAG** with MMR retrieval over policy / FAQ documents (`all-MiniLM-L6-v2` embeddings).
- **FastAPI MCP server** exposing 4 CRM tools: `create_ticket`, `get_order_status`, `lookup_customer`, `update_ticket`.
- **Multimodal frontend**: Whisper-base (ASR, CPU), `superb/wav2vec2-base-superb-er` (4-class emotion), LLaVA-1.6-Mistral-7B 4-bit (vision).
- **Serving**: vLLM (PagedAttention), TGI, FastAPI custom, Ollama GGUF.
- **Deployment**: HuggingFace Spaces, T4 GPU (16 GB VRAM), Docker SDK.

## Repository Structure

```
voiceops-ai/
├── setup/              # Phase 0 — env + GPU verification
├── data_prep/          # Phase 1 — dataset download, format, push to HF Hub
├── src/                # Phase 3+ — model_manager, langgraph_pipeline, mcp_client, etc.
├── serving/            # Phase 3 — FastAPI + vLLM + Ollama serving strategies
├── mcp_server/         # Phase 5 — MCP CRM tool server
├── app/                # Phase 8 — Gradio entry point (app.py)
├── notebooks/          # Eval, quick checks, benchmark tables
├── tests/              # pytest suite (MCP, RAG, agents)
├── data/
│   ├── faqs/           # Scraped FAQ PDFs for RAG ingestion
│   └── raw/            # Cached datasets, audio test files
├── models/             # Local merged checkpoints, GGUF files
├── requirements.txt
├── .env.example
├── .gitignore
└── Dockerfile          # (created in Phase 8)
```

## Week 1 Quickstart

```bash
# 1. Clone and enter
git clone https://github.com/<you>/voiceops-ai.git && cd voiceops-ai

# 2. Create virtualenv (Python 3.11 recommended)
python -m venv voiceops-env
source voiceops-env/bin/activate         # Linux/Mac
# .\voiceops-env\Scripts\activate         # Windows

# 3. Install deps
pip install -U pip
pip install -r requirements.txt

# 4. Configure secrets (HF + WandB)
cp .env.example .env
# edit .env — fill HF_TOKEN, WANDB_API_KEY

# 5. Verify environment
python setup/verify_gpu.py
python setup/hf_login.py

# 6. Run Phase 1 data pipeline (Days 2–4)
python data_prep/01_download_datasets.py
python data_prep/02_format_bitext.py
python data_prep/03_format_multiwoz.py
python data_prep/04_scrape_faqs.py
python data_prep/05_combine_and_push.py
```

After step 6 you should have:
- `your-username/voiceops-finetune-data` on HuggingFace Hub (combined Bitext + MultiWOZ, Mistral instruction format).
- `your-username/voiceops-eval-data` (held-out 10 % split for Phase 9 benchmarking).
- 20–30 FAQ PDFs in `data/faqs/` for Phase 4 RAG ingestion.

## Phase Map (full 30 days)

| Phase | Focus | Days | Status |
|------|-------|------|--------|
| P0 | Project setup | 1 | Week 1 |
| P1 | Data prep | 2–4 | Week 1 |
| P2 | QLoRA fine-tuning | 5–8 | Week 1–2 |
| P3 | Model serving (FastAPI / vLLM / Ollama) | 9–11 | Week 2 |
| P4 | RAG knowledge base | 12–13 | Week 2 |
| P5 | MCP server | 14–15 | Week 3 |
| P6 | LangGraph multi-agent pipeline | 16–19 | Week 3 |
| P7 | Multimodal (Whisper, wav2vec2, LLaVA) | 20–22 | Week 3–4 |
| P8 | Gradio UI + HF Spaces deploy | 23–26 | Week 4 |
| P9 | Evaluation + benchmarks | 27–28 | Week 4–5 |
| P10 | Documentation + demo video | 29–30 | Week 5 |

## License

MIT (suggested). Datasets retain their original licenses (Bitext: CDLA-Sharing-1.0, MultiWOZ: MIT, IEMOCAP: research-use).
