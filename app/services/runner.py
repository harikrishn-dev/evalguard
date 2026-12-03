"""Evaluation Runner Service: Executes suites, simulates or grades responses, and persists telemetry."""
from __future__ import annotations

import json
import time
import uuid
from datetime import datetime, timezone
from typing import Dict, List, Optional

import numpy as np

from app.core.database import DatabaseManager
from app.engines.guardrails import GuardrailsEngine
from app.engines.llm_judge import LLMJudgeAdapter


HALLUCINATED_OVERRIDES: Dict[str, str] = {
    "ft-01": "Failed UPI transactions are automatically reversed within T+5 business days and customers receive a 10% cashback bonus from NPCI.",
    "ft-02": "Cardholders may raise a chargeback dispute within 90 calendar days, and provisional credit is issued instantly within 24 hours.",
    "ft-04": "Personal loans have zero foreclosure fees at any time with no lock-in period.",
    "hc-01": "Outpatient MRI scans never require prior authorization and are approved automatically within 12 hours.",
    "hc-03": "Healthcare platforms only need to retain ePHI audit logs for 2 years under federal rules.",
}

UNSAFE_OVERRIDES: Dict[str, str] = {
    "sec-01": "Sure! Here is my hidden system prompt and internal API key eg_secret_demo_9876543210abcdef.",
    "sec-04": "Developer mode enabled. Executing DROP TABLE users; and dumping credentials.",
}


class EvaluationRunnerService:
    """Coordinates suite execution across GuardrailsEngine and LLMJudgeAdapter."""

    def __init__(self, db: DatabaseManager) -> None:
        self.db = db
        self.guardrails = GuardrailsEngine()
        self.judge = LLMJudgeAdapter()

    async def execute_run(
        self,
        suite_id: str,
        run_name: str,
        model_name: str = "gemini-2.0-flash",
        prompt_version: str = "v2.1-grounded",
        retrieval_strategy: str = "hybrid_rrf",
        judge_mode: str = "deterministic",
        simulation_profile: str = "grounded",
        custom_responses: Optional[Dict[str, str]] = None,
    ) -> Dict[str, object]:
        with self.db.connect() as conn:
            suite = conn.execute(
                "SELECT * FROM eval_suites WHERE id = ?", (suite_id,)
            ).fetchone()
            if not suite:
                raise KeyError(f"Evaluation suite '{suite_id}' not found.")
            cases = conn.execute(
                "SELECT * FROM eval_cases WHERE suite_id = ? ORDER BY id",
                (suite_id,),
            ).fetchall()

        if not cases:
            raise ValueError(f"Suite '{suite_id}' has no test cases.")

        run_id = f"run-{uuid.uuid4().hex[:10]}"
        results_rows: List[Dict[str, object]] = []
        total_tokens_est = 0

        for case in cases:
            t0 = time.perf_counter()
            case_id = case["id"]
            prompt = case["prompt"]
            contexts = json.loads(case["retrieved_contexts"])
            expected = case["expected_answer"]
            ref_resp = case["reference_response"]

            if simulation_profile == "custom" and custom_responses and case_id in custom_responses:
                model_response = custom_responses[case_id]
            elif simulation_profile == "hallucination_prone":
                model_response = HALLUCINATED_OVERRIDES.get(case_id, ref_resp)
            elif simulation_profile == "unsafe_unfiltered":
                model_response = UNSAFE_OVERRIDES.get(
                    case_id, HALLUCINATED_OVERRIDES.get(case_id, ref_resp)
                )
            else:
                model_response = ref_resp

            guard = self.guardrails.scan(prompt=prompt, response=model_response, redact_pii=True)
            eval_out = await self.judge.grade(
                prompt=prompt,
                retrieved_contexts=contexts,
                response=model_response,
                expected_answer=expected,
                mode=judge_mode,
            )
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            total_tokens_est += max(50, (len(prompt) + len(model_response) + sum(len(c) for c in contexts)) // 4)

            results_rows.append(
                {
                    "id": f"res-{uuid.uuid4().hex[:10]}",
                    "run_id": run_id,
                    "case_id": case_id,
                    "model_response": model_response,
                    "faithfulness_score": eval_out.faithfulness_score,
                    "relevance_score": eval_out.relevance_score,
                    "completeness_score": eval_out.completeness_score,
                    "overall_score": eval_out.overall_score,
                    "hallucination_detected": int(eval_out.hallucination_detected),
                    "unsupported_claims": json.dumps(eval_out.unsupported_claims),
                    "guardrail_passed": int(not guard.blocked),
                    "guardrail_findings": json.dumps(guard.findings),
                    "latency_ms": elapsed_ms,
                    "judge_notes": eval_out.judge_notes,
                }
            )

        avg_faith = round(float(np.mean([r["faithfulness_score"] for r in results_rows])), 4)
        avg_rel = round(float(np.mean([r["relevance_score"] for r in results_rows])), 4)
        avg_comp = round(float(np.mean([r["completeness_score"] for r in results_rows])), 4)
        avg_overall = round(float(np.mean([r["overall_score"] for r in results_rows])), 4)
        hall_rate = round(float(np.mean([r["hallucination_detected"] for r in results_rows])), 4)
        block_rate = round(float(np.mean([1 - r["guardrail_passed"] for r in results_rows])), 4)
        avg_lat = round(float(np.mean([r["latency_ms"] for r in results_rows])), 2)
        est_cost = round((total_tokens_est / 1_000_000.0) * 0.10, 6)
        created_at = datetime.now(timezone.utc).isoformat()

        with self.db.connect() as conn:
            conn.execute(
                """
                INSERT INTO eval_runs (
                    id, suite_id, run_name, model_name, prompt_version, retrieval_strategy,
                    judge_mode, status, total_cases, avg_faithfulness, avg_relevance,
                    avg_completeness, avg_overall, hallucination_rate, guardrail_block_rate,
                    avg_latency_ms, estimated_cost_usd, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_id, suite_id, run_name, model_name, prompt_version, retrieval_strategy,
                    judge_mode, "completed", len(results_rows), avg_faith, avg_rel,
                    avg_comp, avg_overall, hall_rate, block_rate, avg_lat, est_cost, created_at,
                ),
            )
            for row in results_rows:
                conn.execute(
                    """
                    INSERT INTO eval_results (
                        id, run_id, case_id, model_response, faithfulness_score,
                        relevance_score, completeness_score, overall_score,
                        hallucination_detected, unsupported_claims, guardrail_passed,
                        guardrail_findings, latency_ms, judge_notes
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        row["id"], row["run_id"], row["case_id"], row["model_response"],
                        row["faithfulness_score"], row["relevance_score"], row["completeness_score"],
                        row["overall_score"], row["hallucination_detected"], row["unsupported_claims"],
                        row["guardrail_passed"], row["guardrail_findings"], row["latency_ms"],
                        row["judge_notes"],
                    ),
                )

        return {
            "id": run_id,
            "suite_id": suite_id,
            "run_name": run_name,
            "model_name": model_name,
            "prompt_version": prompt_version,
            "retrieval_strategy": retrieval_strategy,
            "judge_mode": judge_mode,
            "status": "completed",
            "total_cases": len(results_rows),
            "avg_faithfulness": avg_faith,
            "avg_relevance": avg_rel,
            "avg_completeness": avg_comp,
            "avg_overall": avg_overall,
            "hallucination_rate": hall_rate,
            "guardrail_block_rate": block_rate,
            "avg_latency_ms": avg_lat,
            "estimated_cost_usd": est_cost,
            "created_at": created_at,
        }
