# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

German Invoice OCR + LLM extraction system. Uploads PDF/image invoices, runs PaddleOCR (GPU-accelerated) for text extraction, then sends OCR text to Ollama (Mistral) for structured field extraction. Results are stored in SQLite (default) or PostgreSQL.

## Tech Stack

- **Backend**: FastAPI + uvicorn, Python 3.10 (Conda env `ocr-llm-py310`)
- **OCR**: PaddleOCR with PaddlePaddle GPU; pytesseract as fallback on oneDNN errors
- **LLM**: Ollama serving Mistral locally (HTTP API at `OLLAMA_HOST`)
- **Database**: SQLAlchemy ORM; SQLite by default (`invoice.db`), PostgreSQL via `DATABASE_URL` env var
- **Frontend**: Single-page HTML served as static files from `frontend/`

## Commands

```powershell
# Activate environment
conda activate ocr-llm-py310

# Start Ollama (separate terminal)
ollama serve

# Development server (Windows: omit --reload for stability)
uvicorn backend.main:app --host 0.0.0.0 --port 8000

# Production
uvicorn backend.main:app --host 0.0.0.0 --port 8000

# Health check
Invoke-WebRequest -Uri "http://127.0.0.1:8000/health" -UseBasicParsing | ConvertFrom-Json

# Install dependencies
python -m pip install -r requirements.txt
# Binary deps via conda:
conda install -c conda-forge pymupdf opencv poppler tesseract -y
# GPU Paddle (match your CUDA):
python -m pip install paddlepaddle-gpu -f https://www.paddlepaddle.org.cn/whl/windows.html
```

## Architecture

```
backend/main.py          → FastAPI app, routes, startup/shutdown lifecycle
backend/ocr_engine.py    → OCRProcessor class (singleton via get_ocr_processor())
backend/llm_engine.py    → OllamaClient class (singleton via get_ollama_client())
backend/models.py        → Pydantic response models + SQLAlchemy InvoiceRecord model
backend/database.py      → SQLAlchemy engine, session factory, get_db() dependency
prompts/                 → LLM prompt templates (invoice_extraction_prompt.txt)
frontend/index.html      → Single-page UI (upload, results, confidence scores)
data/uploads/            → Uploaded files stored by extraction_id
data/results/            → (reserved for result artifacts)
logs/                    → Application logs
```

**Data flow**: `POST /extract-invoice` → save file → OCR (PaddleOCR) → LLM (Ollama/Mistral) → parse JSON → validate with Pydantic → compute confidence scores → save to DB → return response.

**Singleton pattern**: Both `OCRProcessor` and `OllamaClient` use module-level singletons (`_ocr_instance`, `_ollama_instance`). First call initializes; subsequent calls return the same instance. Call `close_ocr_processor()` on shutdown.

**Prompt loading**: LLM prompt is loaded from `prompts/invoice_extraction_prompt.txt` by default, overridable via `LLM_PROMPT_FILE` env var. If neither exists, a built-in German default is used.

**Confidence scoring**: Three-level scoring — OCR confidence (from PaddleOCR), LLM confidence (average of field confidences), pipeline confidence (weighted: 0.4*OCR + 0.6*LLM minus validation warning penalty).

## Key Environment Variables

| Variable | Default | Purpose |
|---|---|---|
| `OLLAMA_HOST` | `http://localhost:11434` | Ollama service URL |
| `OLLAMA_MODEL` | `mistral` | LLM model name |
| `OCR_USE_GPU` | `true` | Enable GPU for PaddleOCR |
| `OCR_LANG` | `de,en` | OCR languages |
| `DATABASE_URL` | SQLite `invoice.db` | Database connection string |
| `LLM_PROMPT_FILE` | `prompts/invoice_extraction_prompt.txt` | Custom prompt file path |
| `LLM_TEMPERATURE` | `0.0` | LLM temperature |
| `LLM_MAX_TOKENS` | `1000` | Max tokens for LLM response |
| `FASTAPI_HOST` / `FASTAPI_PORT` | `0.0.0.0` / `8000` | Server bind address |
| `LOG_LEVEL` | `INFO` | Python logging level |

## API Endpoints

- `POST /extract-invoice` — Upload PDF/image, returns extracted invoice data
- `GET /extraction/{id}` — Retrieve extraction result by ID
- `GET /extractions` — List extractions with pagination (`skip`, `limit`, `status`, `user_id`, `batch_id`)
- `GET /health` — Health check (OCR, LLM, DB status)
- `GET /` — Frontend UI
- `GET /docs` — Swagger/OpenAPI docs

## Common Issues

- **oneDNN runtime errors**: PaddlePaddle oneDNN issues are common on Windows. The code disables MKLDNN at startup and falls back to pytesseract if Paddle fails.
- **PaddleOCR model download**: First run downloads models to `~/.paddleocr/whl/` — this is expected.
- **numpy ABI mismatch**: Use `numpy==1.26.4` to stay compatible with PaddlePaddle.
- **Ollama not responding**: Ensure `ollama serve` is running and `ollama pull mistral` has been executed.
- **Windows DLL issues**: The app auto-creates `zlibwapi.dll` alias from `zlib.dll` in conda's `Library/bin/` if missing.
