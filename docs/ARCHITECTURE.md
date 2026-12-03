# EvalGuard Architecture & Engineering Decisions

## 1. System Overview

EvalGuard is designed as a modular, production-minded AI quality assurance and guardrails service. Rather than wrapping a single LLM call in a thin UI, it separates **security scanning**, **claim-level groundedness evaluation**, **hybrid information retrieval**, **statistical CI/CD regression gating**, and **persistent telemetry storage** into independent, unit-testable engines behind a versioned FastAPI REST API (`/api/v1`).

## 2. Architectural Layers

1. **Presentation Layer (`app/static/`)**
   - Zero-dependency dark-mode Single-Page Application (HTML5, CSS3, Vanilla JS, inline SVG charts).
   - Eliminates frontend build-chain fragility and external CDN outages while keeping page load latency minimal.
   - Five operational views: Overview & Telemetry, Eval Suites & Runner, Regression Gate (A/B Diff), Live Guardrails Playground, and Hybrid Retrieval Lab.

2. **API & Security Layer (`app/main.py`, `app/api/routes.py`, `app/core/security.py`, `app/schemas/models.py`)**
   - **Strict Payload Validation**: Pydantic schemas enforce string length bounds, non-blank prompts, enum constraints, and array limits (`422 Unprocessable Entity` on invalid input).
   - **Rate Limiting**: Per-IP sliding-window rate limiter (`SlidingWindowRateLimiter`) returning `429 Too Many Requests` with `X-RateLimit-Remaining` headers.
   - **Optional Constant-Time API Key Auth**: When `EVALGUARD_API_KEY` is configured, mutating routes verify `X-API-Key` using `hmac.compare_digest` to prevent timing attacks.
   - **Defensive HTTP Headers**: `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy`, and `Permissions-Policy`.

3. **Core AI/ML & Statistical Engines (`app/engines/`)**
   - **`guardrails.py`**: Weighted regex & structural prompt-injection detector, PII scanner/redactor (emails, phones, SSNs, API keys, IPv4, and **Luhn-validated** credit cards to eliminate false positives on 16-digit order IDs), and unsafe policy scanner.
   - **`evaluator.py`**: Splits candidate responses into atomic claims, computes TF-IDF cosine similarity + lexical overlap against retrieved context chunks, and runs a **numeric consistency check** that penalizes and flags fabricated statistics, dates, or SLA numbers not grounded in retrieved context.
   - **`retrieval.py`**: Pure-NumPy implementations of **Okapi BM25** (`k1=1.5, b=0.75`), **L2-normalized TF-IDF Cosine Vector Search**, and **Hybrid Reciprocal Rank Fusion (RRF, `k=60`)**, plus an automated IR benchmark computing `Recall@K`, `Precision@K`, `MRR`, and `NDCG@K`.
   - **`statistics.py`**: Computes paired mean delta, **2,000-resample Paired Bootstrap 95% Confidence Intervals**, **Wilcoxon Signed-Rank Test** (with Paired t-test fallback via SciPy), and **Cohen's d** effect size to produce a deterministic `PASS` / `WARN` / `FAIL` CI/CD deployment gate verdict.
   - **`llm_judge.py`**: Optional async `httpx` integration with Google Gemini Free Tier (`gemini-2.0-flash`) using structured JSON rubric output, with automatic graceful fallback to the local deterministic engine when `GEMINI_API_KEY` is unset or rate-limited.

4. **Persistence Layer (`app/core/database.py`)**
   - Normalized SQLite schema with foreign keys and indexes across `eval_suites`, `eval_cases`, `eval_runs`, `eval_results`, and `guardrail_logs`.
   - Strictly parameterized SQL queries (`?` placeholders) prevent SQL injection.
   - Designed for clean migration to PostgreSQL by swapping the connection manager.

## 3. Key Trade-Offs

| Decision | Trade-Off Considered | Rationale |
|---|---|---|
| Deterministic claim-grounding + optional Gemini Judge | Pure LLM-as-a-Judge vs. hybrid local-first | Pure LLM judges cost quota, add latency, and fail offline; local-first gives sub-millisecond deterministic testing in CI/CD while supporting free-tier Gemini grading when enabled. |
| SQLite default storage | SQLite vs. hosted PostgreSQL | Zero-cost, zero-setup local persistence that works immediately for reviewers and free-tier containers; normalized relational schema mirrors PostgreSQL. |
| Luhn checksum validation for card PII | Regex-only vs. regex + Luhn check | Regex-only flags benign 16-digit order/tracking IDs; Luhn checksum eliminates those false positives with O(n) overhead. |
| Paired Bootstrap + Wilcoxon gate | Simple threshold vs. statistical test | Small eval suites can fluctuate by chance; pairing confidence intervals and hypothesis tests prevents noisy CI/CD false alarms. |
