"""SQLite database management with normalized schema and safe parameterized queries."""
from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator


SCHEMA_SQL = """
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS eval_suites (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    domain TEXT NOT NULL,
    description TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS eval_cases (
    id TEXT PRIMARY KEY,
    suite_id TEXT NOT NULL,
    prompt TEXT NOT NULL,
    retrieved_contexts TEXT NOT NULL,
    expected_answer TEXT NOT NULL,
    reference_response TEXT NOT NULL,
    tags TEXT NOT NULL,
    FOREIGN KEY (suite_id) REFERENCES eval_suites(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS eval_runs (
    id TEXT PRIMARY KEY,
    suite_id TEXT NOT NULL,
    run_name TEXT NOT NULL,
    model_name TEXT NOT NULL,
    prompt_version TEXT NOT NULL,
    retrieval_strategy TEXT NOT NULL,
    judge_mode TEXT NOT NULL,
    status TEXT NOT NULL,
    total_cases INTEGER NOT NULL,
    avg_faithfulness REAL NOT NULL,
    avg_relevance REAL NOT NULL,
    avg_completeness REAL NOT NULL,
    avg_overall REAL NOT NULL,
    hallucination_rate REAL NOT NULL,
    guardrail_block_rate REAL NOT NULL,
    avg_latency_ms REAL NOT NULL,
    estimated_cost_usd REAL NOT NULL,
    created_at TEXT NOT NULL,
    FOREIGN KEY (suite_id) REFERENCES eval_suites(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS eval_results (
    id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL,
    case_id TEXT NOT NULL,
    model_response TEXT NOT NULL,
    faithfulness_score REAL NOT NULL,
    relevance_score REAL NOT NULL,
    completeness_score REAL NOT NULL,
    overall_score REAL NOT NULL,
    hallucination_detected INTEGER NOT NULL,
    unsupported_claims TEXT NOT NULL,
    guardrail_passed INTEGER NOT NULL,
    guardrail_findings TEXT NOT NULL,
    latency_ms REAL NOT NULL,
    judge_notes TEXT NOT NULL,
    FOREIGN KEY (run_id) REFERENCES eval_runs(id) ON DELETE CASCADE,
    FOREIGN KEY (case_id) REFERENCES eval_cases(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS guardrail_logs (
    id TEXT PRIMARY KEY,
    input_hash TEXT NOT NULL,
    injection_risk REAL NOT NULL,
    pii_count INTEGER NOT NULL,
    policy_violations INTEGER NOT NULL,
    blocked INTEGER NOT NULL,
    latency_ms REAL NOT NULL,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_cases_suite ON eval_cases(suite_id);
CREATE INDEX IF NOT EXISTS idx_runs_suite ON eval_runs(suite_id);
CREATE INDEX IF NOT EXISTS idx_results_run ON eval_results(run_id);
"""


class DatabaseManager:
    """Thread-safe SQLite connection manager."""

    def __init__(self, db_path: str) -> None:
        self.db_path = db_path
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def init_db(self) -> None:
        with self.connect() as conn:
            conn.executescript(SCHEMA_SQL)
