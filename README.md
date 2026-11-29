# 🤖 DocChat AI — Intelligent Document Q&A & Toxicity Detection

[![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python&logoColor=white)](https://python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-Backend-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com)
[![Streamlit](https://img.shields.io/badge/Streamlit-Frontend-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io)
[![HuggingFace](https://img.shields.io/badge/🤗_TinyLlama-1.1B-yellow)](https://huggingface.co/TinyLlama/TinyLlama-1.1B-Chat-v1.0)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

> A fully local, privacy-first AI system that answers questions from your documents and detects toxic comments — powered by a LoRA fine-tuned TinyLlama-1.1B, running entirely on your machine with zero cloud dependencies.

---

## 🎯 Project Overview

**DocChat AI** is an end-to-end AI-powered document interaction and content moderation system built on **TinyLlama-1.1B**. It runs 100% locally — no internet, no external APIs, no vector databases.

### What It Does

| Feature | Description |
|---|---|
| 📄 **Document Q&A** | Upload a `.txt` or `.pdf` file and ask natural-language questions grounded in its content |
| 🛡️ **Toxicity Detection** | Classify any text as `safe` or `toxic` with an explanation and confidence score |
| 🧠 **Fine-Tuned LLM** | LoRA/QLoRA fine-tuned TinyLlama-1.1B for both tasks using instruction-tuned prompts |
| 💻 **Fully Offline** | Runs entirely on consumer hardware (~2.5 GB RAM) with no cloud dependency |
| 🖥️ **Interactive Chat UI** | Streamlit-based chat interface with document upload, mode switching, and status monitoring |

### Key Highlights

- **Privacy-First:** All inference happens on your local machine — your documents never leave your computer
- **Lightweight:** Only 1.1B parameters; fits in 4 GB VRAM (GPU) or runs on CPU
- **LoRA Fine-Tuning:** Updates <0.5% of parameters using Low-Rank Adaptation (rank r=8)
- **QLoRA Auto-Detection:** Automatically applies 4-bit NF4 quantization when a CUDA GPU is detected
- **Production-Ready API:** FastAPI backend with health checks, input validation, and proper error handling
- **Comprehensive Evaluation:** ROUGE-1/2/L, BERTScore F1, and weighted F1 metrics

---

## 🏗️ System Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                     DocChat AI System                       │
├─────────────────────────────────────────────────────────────┤
│                                                             │
│   ┌──────────────┐    HTTP/JSON     ┌──────────────────┐   │
│   │  Streamlit   │ ◄──────────────► │    FastAPI        │   │
│   │  Chat UI     │   /ask           │    Backend        │   │
│   │  (ui.py)     │   /predict       │    (api.py)       │   │
│   │              │   /health        │                    │   │
│   │  • File      │                  │  • TinyLlama-1.1B │   │
│   │    Upload    │                  │  • LoRA Adapter    │   │
│   │  • Chat      │                  │  • Toxicity Det.   │   │
│   │  • Mode      │                  │  • Doc Q&A         │   │
│   │    Toggle    │                  │  • Input Validate  │   │
│   └──────────────┘                  └────────┬───────────┘   │
│                                              │               │
│   ┌──────────────┐    ┌──────────────┐    ┌──┴───────────┐  │
│   │  data_gen.py │    │  train.py    │    │  eval.py     │  │
│   │  Synthetic   │───►│  LoRA/QLoRA  │───►│  ROUGE-L     │  │
│   │  Q&A Pairs   │    │  Fine-Tune   │    │  BERTScore   │  │
│   │  Generator   │    │  Pipeline    │    │  F1 Metrics  │  │
│   └──────────────┘    └──────────────┘    └──────────────┘  │
│                                                             │
└─────────────────────────────────────────────────────────────┘
```

---

## 🛠️ Tech Stack

| Layer | Technology | Purpose |
|---|---|---|
| **LLM** | TinyLlama-1.1B-Chat-v1.0 | Base language model (1.1B params) |
| **Fine-Tuning** | PEFT / LoRA / QLoRA | Parameter-efficient fine-tuning (<0.5% params) |
| **Training** | HuggingFace `trl.SFTTrainer` | Supervised fine-tuning with instruction format |
| **Backend** | FastAPI + Uvicorn | REST API with async thread-pool inference |
| **Frontend** | Streamlit | Interactive chat UI with file upload |
| **Evaluation** | ROUGE, BERTScore, sklearn F1 | Multi-metric model quality assessment |
| **Package Mgmt** | `uv` | 10× faster dependency resolution + lockfile |
| **Quantization** | BitsAndBytes (NF4) | 4-bit quantization for GPU-constrained environments |

---

## Design Rationale & Choices

This section documents the "why" behind every major decision.

### 1. Model: TinyLlama-1.1B-Chat-v1.0
**Why:** At 1.1B parameters it fits in consumer RAM (≈2.5 GB fp32) and supports chat-style instruction-following out of the box. Larger models (e.g. LLaMA-7B) would not run locally without a GPU.

### 2. Package Manager: `uv`
**Why:** `uv` resolves dependencies ~10× faster than pip and creates a reproducible lockfile (`uv.lock`). The project uses `pyproject.toml` as the single source of truth for dependencies.

### 3. Fine-tuning Strategy: LoRA (not full fine-tune)
**Why:** Full fine-tuning a 1.1B model requires >8 GB VRAM. With LoRA (rank r=8), we inject small trainable matrices into the attention layers, updating <0.5% of parameters. This fits in 4 GB VRAM (or CPU RAM). QLoRA (4-bit quantisation) is applied automatically when a CUDA GPU is detected.

### 4. Instruction Format — Critical Design Decision
The same format is used in **both** `train.py` and `api.py`. A mismatch is the single most common cause of degraded fine-tuned model accuracy.

| Task | Prompt format |
|------|---------------|
| Toxicity | `### Comment: <text>\n### Output: safe\|toxic` |
| Q&A | `### Context: <text>\n### Question: <text>\n### Answer: <text>` |

### 5. API Threading: `def` not `async def`
**Why:** Torch model generation is CPU-bound. If the endpoint is declared `async def`, it runs in the single-threaded event loop, blocking all other requests and causing UI timeouts. Plain `def` endpoints are automatically dispatched to FastAPI's thread pool.

### 6. Token Limits
- Toxicity: `max_new_tokens=10` (the model only needs to emit `safe` or `toxic`)
- Q&A: `max_new_tokens=60` (answers are kept concise; the 2048-token context limit is respected)

---

## Project Structure

```
docchat-ai/
├── api.py          # FastAPI backend — inference endpoints
├── train.py        # LoRA fine-tuning pipeline
├── data_gen.py     # Synthetic Q&A data generator
├── eval.py         # ROUGE-L, F1, BERTScore evaluation
├── ui.py           # Streamlit chat interface
├── data/
│   ├── sample_doc.txt    # Example document for data generation
│   └── train.jsonl       # Training data (JSONL)
├── outputs/              # Saved LoRA adapter (created by train.py)
└── pyproject.toml        # Dependencies managed by uv
```

---

## Quick Start

### 1. Install dependencies
```bash
uv sync
```

### 2. (Optional) Generate more training data
```bash
uv run python data_gen.py --input data/sample_doc.txt --num 20
```

### 3. Fine-tune the model
```bash
uv run python train.py
```

### 4. Start the backend
```bash
uv run uvicorn api:app --host 0.0.0.0 --port 8000
```

### 5. Start the UI
```bash
uv run streamlit run ui.py
```

---

## Edge Cases Handled

| Layer | Edge Case | Handling |
|-------|-----------|----------|
| API | Empty comment or document | HTTP 422 with clear message |
| API | Model not yet loaded | HTTP 503 with retry hint |
| API | Ambiguous model output | Keyword heuristic fallback |
| API | Very long inputs | Truncated to fit context window |
| UI | API offline | Red status indicator in sidebar |
| UI | Request timeout | User-friendly timeout message |
| UI | No document uploaded (Q&A mode) | Warning prompt, no API call |
| Train | Missing data file | Clear error and instructions |

---

## Evaluation

Run against a held-out evaluation set:
```bash
uv run python eval.py --file data/eval_results.jsonl
```

Reports:
- Toxicity: Weighted F1 + full classification report
- Q&A: ROUGE-1, ROUGE-2, ROUGE-L
- Q&A: BERTScore F1 (if available)
