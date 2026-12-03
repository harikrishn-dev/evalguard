# EvalGuard — LLM & RAG Evaluation, Guardrails & Regression Testing Platform

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-REST%20API-009688?logo=fastapi&logoColor=white)
![SQLite](https://img.shields.io/badge/SQLite-Relational%20Store-003B57?logo=sqlite&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-22c55e)

**EvalGuard** is a production-minded AI engineering platform that evaluates RAG & LLM applications for **claim-level faithfulness**, **numeric hallucination detection**, **prompt-injection & PII guardrails**, **hybrid retrieval quality (BM25 + Vector RRF)**, and **statistical CI/CD regression gating**—all running 100% free with zero paid APIs required.

---

## Problem Statement

Shipping a RAG chatbot prototype is easy; proving it is safe, accurate, and regression-free before deployment is where most real-world AI systems fail:

- **Silent Hallucinations**: Prompt tweaks or chunking changes frequently introduce fabricated numbers, dates, or policy terms not grounded in retrieved context.
- **Security & PII Exposure**: Unfiltered prompts expose applications to prompt injection, jailbreaks, and accidental leakage of emails, SSNs, API keys, or credit card numbers.
- **Noisy "Vibe-Check" Releases**: Teams promote new prompt/model versions without paired statistical testing, risking undetected quality regressions in production.

**EvalGuard** solves this by providing an end-to-end evaluation, guardrails, retrieval benchmarking, and statistical regression gating workbench.

---

## Key Features

- **Claim-Level RAG Faithfulness & Numeric Hallucination Detector**: Decomposes candidate LLM responses into atomic claims, scores TF-IDF cosine & lexical grounding against retrieved chunks, and flags ungrounded numbers/percentages/SLAs.
- **Real-Time Guardrails Engine**:
  - Weighted prompt-injection & jailbreak risk scoring.
  - PII detection & redaction (emails, phone numbers, SSNs, API keys, IPv4, and **Luhn-validated credit cards** to avoid false positives on 16-digit order IDs).
  - Unsafe policy / destructive SQL / credential leak blocking.
- **Statistical CI/CD Regression Gate (A/B Diff)**: Compares Baseline vs. Candidate evaluation runs using **Paired Bootstrap 95% Confidence Intervals**, **Wilcoxon Signed-Rank / Paired t-tests (SciPy)**, and **Cohen's d** to emit automated `PASS` / `WARN` / `FAIL` deployment verdicts.
- **Hybrid Retrieval Benchmark Lab**: Pure-NumPy implementations of **Okapi BM25**, **TF-IDF Cosine Vector Search**, and **Reciprocal Rank Fusion (RRF, `k=60`)** evaluated with `Recall@K`, `Precision@K`, `MRR`, and `NDCG@K`.
- **Optional Google Gemini Free-Tier LLM-as-a-Judge**: Plug in a free `GEMINI_API_KEY` for rubric-based LLM grading, or run 100% locally with the deterministic engine and automatic fallback.
- **Production-Minded API Security**: Strict Pydantic payload validation, sliding-window per-IP rate limiting, optional constant-time `X-API-Key` authentication (`hmac.compare_digest`), parameterized SQLite queries, and defensive HTTP headers.

---

## Architecture

```mermaid
flowchart LR
    UI["Dark-Mode Web Dashboard<br/>(HTML/CSS/JS + SVG Charts)"] -->|REST JSON| API["FastAPI /api/v1<br/>Pydantic · Rate Limit · API Key"]
    API --> G["Guardrails Engine<br/>Prompt Injection · Luhn PII · Policy"]
    API --> E["Evaluator Engine<br/>Claim Grounding · Numeric Hallucination"]
    API --> J["LLM Judge Adapter<br/>Gemini Free Tier + Local Fallback"]
    API --> R["Hybrid Retrieval Engine<br/>BM25 · TF-IDF · RRF (k=60)"]
    API --> S["Statistical Gate Engine<br/>Bootstrap 95% CI · Wilcoxon · Cohen's d"]
    API --> DB[("SQLite Database<br/>Suites · Cases · Runs · Results · Logs")]
```

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for detailed design decisions and trade-offs.

---

## Verified Telemetry & Benchmarks

![EvalGuard Verified Live Telemetry](docs/screenshots/dashboard_telemetry.svg)

All numbers below were measured directly from live local runs of EvalGuard's pre-seeded benchmark suites:

| Evaluation / Benchmark | Measured Metric | Result |
|---|---|---|
| **FinTech RAG Baseline (`v1.0-naive`)** | Avg Faithfulness / Hallucination Rate | `60.6%` / `50.0%` |
| **FinTech RAG Candidate (`v2.1-grounded`)** | Avg Faithfulness / Hallucination Rate | `96.0%` / `0.0%` |
| **Statistical Regression Gate (v1.0 → v2.1)** | Verdict / Mean Delta / 95% Bootstrap CI | `PASS` / `+26.0%` / `[+7.9%, +45.1%]` (`d = 0.91`) |
| **Hybrid RRF Retrieval (15-Doc Corpus, Top-3)** | Recall@3 / MRR / NDCG@3 | `93.8%` / `1.000` / `0.952` |
| **Automated Test Suite (`unittest`)** | Unit + API + Security Integration Tests | `16 / 16 passed` in `0.27s` |
| **Local Evaluation Latency** | Average per-case evaluation latency | `0.71 ms` |

---

## Technology Stack

- **Backend**: Python 3.11, FastAPI, Uvicorn, Pydantic, HTTPX
- **AI/ML & Statistics**: NumPy, Pandas, SciPy (Wilcoxon signed-rank, paired t-test, bootstrap resampling), custom Okapi BM25 / TF-IDF / RRF retrieval & claim-grounding engines
- **Optional LLM Integration**: Google Gemini API (`gemini-2.0-flash`, free tier) with automatic deterministic fallback
- **Database**: SQLite3 with normalized relational schema and foreign keys
- **Frontend**: Responsive dark-mode Single-Page Application (HTML5, CSS3, Vanilla JS, SVG visualizations)
- **Deployment**: Docker + Render free-tier blueprint (`render.yaml`)

---

## Installation & Quick Start

```bash
# 1. Clone the repository
git clone https://github.com/harikrishn-dev/evalguard.git
cd evalguard

# 2. Create and activate a virtual environment
python3 -m venv .venv
source .venv/bin/activate   # On Windows: .venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. (Optional) Configure environment variables
cp .env.example .env

# 5. Start the application
uvicorn app.main:app --reload --port 8000
```

Open in your browser:
- **Web Dashboard**: `http://127.0.0.1:8000`
- **Interactive OpenAPI / Swagger Docs**: `http://127.0.0.1:8000/docs`

---

## API Reference

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/api/v1/health` | Service health, version, Gemini judge status, and DB counts |
| `GET` | `/api/v1/dashboard/summary` | Aggregated KPIs and recent evaluation runs |
| `GET` | `/api/v1/suites` | List all evaluation suites with case counts |
| `GET` | `/api/v1/suites/{suite_id}` | Fetch suite metadata and test cases |
| `POST` | `/api/v1/suites` | Create a new custom evaluation suite |
| `GET` | `/api/v1/runs` | List evaluation runs (optional `?suite_id=` filter) |
| `GET` | `/api/v1/runs/{run_id}` | Inspect case-level scores, unsupported claims, and guardrail findings |
| `POST` | `/api/v1/runs` | Trigger a new evaluation run on a suite |
| `POST` | `/api/v1/runs/compare` | Run paired statistical regression gate (`PASS` / `WARN` / `FAIL`) |
| `POST` | `/api/v1/guardrails/scan` | Live prompt-injection, Luhn PII redaction, policy, and faithfulness scan |
| `GET` | `/api/v1/retrieval/benchmark` | Compare BM25 vs. TF-IDF vs. Hybrid RRF (`Recall@K`, `MRR`, `NDCG@K`) |
| `POST` | `/api/v1/retrieval/search` | Interactive corpus search with per-strategy score breakdown |

---

## Running Tests

```bash
python3 -m unittest discover -s tests -v
```

---

## Free Deployment Guide (Render / Docker)

EvalGuard includes both a `Dockerfile` and a `render.yaml` blueprint for zero-cost deployment on [Render's Free Web Service tier](https://render.com/docs/free):

1. Connect your GitHub repository to Render (`New +` → `Blueprint` or `Web Service`).
2. Render automatically detects `render.yaml`, installs `requirements.txt`, and runs `uvicorn app.main:app --host 0.0.0.0 --port $PORT`.
3. *(Optional)* Add `GEMINI_API_KEY` or `EVALGUARD_API_KEY` in the Render Environment tab.

**Free-Tier Limitations & Alternatives**:
- Render's free web tier spins down after 15 minutes of inactivity and uses an ephemeral filesystem (SQLite re-seeds cleanly on cold start). For persistent free database storage, swap SQLite for a free-tier PostgreSQL instance on Neon or Supabase.
- Google Gemini API free tier enforces per-minute request quotas; EvalGuard automatically falls back to its local deterministic engine whenever the API key is omitted or rate-limited.

---

## Future Improvements

- Add dense neural embedding provider support (e.g., local ONNX `all-MiniLM-L6-v2` or Gemini `text-embedding-004`) alongside BM25 and TF-IDF in the Hybrid RRF lab.
- Add GitHub Actions CI/CD workflow integration that fails Pull Requests automatically when `/api/v1/runs/compare` returns `FAIL`.
- Add PostgreSQL + Alembic migration support for multi-tenant production deployments.

---

## License

MIT License — see [LICENSE](LICENSE).
