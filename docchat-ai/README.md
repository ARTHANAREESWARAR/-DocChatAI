# DocChat AI — Intelligent Document Q&A & Toxicity Detection

**Developed for the Daivtech Solutions AI Developer Intern Assignment.**

---

## Overview

DocChat AI is a fully local, end-to-end AI system built on **TinyLlama-1.1B** that:
- **Answers questions** grounded in uploaded documents (no internet, no RAG, no vector DB)
- **Classifies comments** as `safe` or `toxic` with an explanation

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
