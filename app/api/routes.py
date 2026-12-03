"""Versioned REST API routes (/api/v1) for EvalGuard."""
from __future__ import annotations

import hashlib
import json
import time
import uuid
from datetime import datetime, timezone
from typing import Dict, List

from fastapi import APIRouter, Depends, HTTPException, Query, Request, status

from app.core.config import get_settings
from app.core.database import DatabaseManager
from app.core.security import verify_api_key
from app.engines.evaluator import EvaluatorEngine
from app.engines.guardrails import GuardrailsEngine
from app.engines.retrieval import HybridRetrievalEngine
from app.engines.statistics import compare_paired_runs
from app.schemas.models import (
    CompareRunsRequest,
    CreateSuiteRequest,
    GuardrailScanRequest,
    GuardrailScanResponse,
    RetrievalQueryRequest,
    TriggerRunRequest,
)
from app.services.runner import EvaluationRunnerService

router = APIRouter(prefix="/api/v1", tags=["EvalGuard API v1"])

_guardrails = GuardrailsEngine()
_evaluator = EvaluatorEngine()
_retrieval = HybridRetrievalEngine()


def _get_db(request: Request) -> DatabaseManager:
    return request.app.state.db


@router.get("/health")
def health_check(request: Request) -> Dict[str, object]:
    settings = get_settings()
    db = _get_db(request)
    with db.connect() as conn:
        suites_cnt = conn.execute("SELECT COUNT(*) FROM eval_suites").fetchone()[0]
        runs_cnt = conn.execute("SELECT COUNT(*) FROM eval_runs").fetchone()[0]
    return {
        "status": "healthy",
        "app": settings.app_name,
        "version": settings.app_version,
        "gemini_judge_configured": bool(settings.gemini_api_key),
        "suites_count": suites_cnt,
        "runs_count": runs_cnt,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


@router.get("/dashboard/summary")
def dashboard_summary(request: Request) -> Dict[str, object]:
    db = _get_db(request)
    with db.connect() as conn:
        runs = conn.execute(
            """
            SELECT r.*, s.name AS suite_name, s.domain AS suite_domain
            FROM eval_runs r
            JOIN eval_suites s ON s.id = r.suite_id
            ORDER BY r.created_at DESC
            """
        ).fetchall()
        suites_cnt = conn.execute("SELECT COUNT(*) FROM eval_suites").fetchone()[0]
        cases_cnt = conn.execute("SELECT COUNT(*) FROM eval_cases").fetchone()[0]
        scans_cnt = conn.execute("SELECT COUNT(*) FROM guardrail_logs").fetchone()[0]
        blocked_scans = conn.execute(
            "SELECT COUNT(*) FROM guardrail_logs WHERE blocked = 1"
        ).fetchone()[0]

    run_dicts = [dict(r) for r in runs]
    if run_dicts:
        avg_faith = round(sum(r["avg_faithfulness"] for r in run_dicts) / len(run_dicts), 4)
        avg_overall = round(sum(r["avg_overall"] for r in run_dicts) / len(run_dicts), 4)
        avg_hall = round(sum(r["hallucination_rate"] for r in run_dicts) / len(run_dicts), 4)
        avg_lat = round(sum(r["avg_latency_ms"] for r in run_dicts) / len(run_dicts), 2)
    else:
        avg_faith = avg_overall = avg_hall = avg_lat = 0.0

    return {
        "kpis": {
            "total_suites": suites_cnt,
            "total_cases": cases_cnt,
            "total_runs": len(run_dicts),
            "avg_faithfulness": avg_faith,
            "avg_overall_score": avg_overall,
            "avg_hallucination_rate": avg_hall,
            "avg_latency_ms": avg_lat,
            "live_guardrail_scans": scans_cnt,
            "live_guardrail_blocks": blocked_scans,
        },
        "recent_runs": run_dicts[:12],
    }


@router.get("/suites")
def list_suites(request: Request) -> List[Dict[str, object]]:
    db = _get_db(request)
    with db.connect() as conn:
        rows = conn.execute(
            """
            SELECT s.*, COUNT(c.id) AS case_count
            FROM eval_suites s
            LEFT JOIN eval_cases c ON c.suite_id = s.id
            GROUP BY s.id
            ORDER BY s.created_at ASC
            """
        ).fetchall()
    return [dict(r) for r in rows]


@router.get("/suites/{suite_id}")
def get_suite_detail(suite_id: str, request: Request) -> Dict[str, object]:
    db = _get_db(request)
    with db.connect() as conn:
        suite = conn.execute(
            "SELECT * FROM eval_suites WHERE id = ?", (suite_id,)
        ).fetchone()
        if not suite:
            raise HTTPException(status_code=404, detail=f"Suite '{suite_id}' not found.")
        cases = conn.execute(
            "SELECT * FROM eval_cases WHERE suite_id = ? ORDER BY id", (suite_id,)
        ).fetchall()

    formatted_cases = []
    for c in cases:
        item = dict(c)
        item["retrieved_contexts"] = json.loads(item["retrieved_contexts"])
        item["tags"] = json.loads(item["tags"])
        formatted_cases.append(item)

    result = dict(suite)
    result["cases"] = formatted_cases
    return result


@router.post("/suites", status_code=status.HTTP_201_CREATED, dependencies=[Depends(verify_api_key)])
def create_suite(payload: CreateSuiteRequest, request: Request) -> Dict[str, object]:
    db = _get_db(request)
    suite_id = f"suite-{uuid.uuid4().hex[:8]}"
    now = datetime.now(timezone.utc).isoformat()
    with db.connect() as conn:
        conn.execute(
            """
            INSERT INTO eval_suites (id, name, domain, description, created_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (suite_id, payload.name, payload.domain, payload.description, now),
        )
        for idx, case in enumerate(payload.cases, start=1):
            conn.execute(
                """
                INSERT INTO eval_cases (
                    id, suite_id, prompt, retrieved_contexts,
                    expected_answer, reference_response, tags
                )
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    f"{suite_id}-c{idx:02d}",
                    suite_id,
                    case.prompt,
                    json.dumps(case.retrieved_contexts),
                    case.expected_answer,
                    case.reference_response,
                    json.dumps(case.tags),
                ),
            )
    return {"id": suite_id, "name": payload.name, "case_count": len(payload.cases)}


@router.get("/runs")
def list_runs(
    request: Request, suite_id: str | None = Query(default=None)
) -> List[Dict[str, object]]:
    db = _get_db(request)
    with db.connect() as conn:
        if suite_id:
            rows = conn.execute(
                """
                SELECT r.*, s.name AS suite_name
                FROM eval_runs r
                JOIN eval_suites s ON s.id = r.suite_id
                WHERE r.suite_id = ?
                ORDER BY r.created_at DESC
                """,
                (suite_id,),
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT r.*, s.name AS suite_name
                FROM eval_runs r
                JOIN eval_suites s ON s.id = r.suite_id
                ORDER BY r.created_at DESC
                """
            ).fetchall()
    return [dict(r) for r in rows]


@router.get("/runs/{run_id}")
def get_run_detail(run_id: str, request: Request) -> Dict[str, object]:
    db = _get_db(request)
    with db.connect() as conn:
        run = conn.execute(
            """
            SELECT r.*, s.name AS suite_name, s.domain AS suite_domain
            FROM eval_runs r
            JOIN eval_suites s ON s.id = r.suite_id
            WHERE r.id = ?
            """,
            (run_id,),
        ).fetchone()
        if not run:
            raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found.")
        rows = conn.execute(
            """
            SELECT res.*, c.prompt, c.retrieved_contexts, c.expected_answer, c.tags
            FROM eval_results res
            JOIN eval_cases c ON c.id = res.case_id
            WHERE res.run_id = ?
            ORDER BY res.case_id
            """,
            (run_id,),
        ).fetchall()

    results = []
    for r in rows:
        item = dict(r)
        item["retrieved_contexts"] = json.loads(item["retrieved_contexts"])
        item["tags"] = json.loads(item["tags"])
        item["unsupported_claims"] = json.loads(item["unsupported_claims"])
        item["guardrail_findings"] = json.loads(item["guardrail_findings"])
        item["hallucination_detected"] = bool(item["hallucination_detected"])
        item["guardrail_passed"] = bool(item["guardrail_passed"])
        results.append(item)

    output = dict(run)
    output["results"] = results
    return output


@router.post("/runs", status_code=status.HTTP_201_CREATED, dependencies=[Depends(verify_api_key)])
async def trigger_run(payload: TriggerRunRequest, request: Request) -> Dict[str, object]:
    db = _get_db(request)
    runner = EvaluationRunnerService(db)
    try:
        return await runner.execute_run(
            suite_id=payload.suite_id,
            run_name=payload.run_name,
            model_name=payload.model_name,
            prompt_version=payload.prompt_version,
            retrieval_strategy=payload.retrieval_strategy,
            judge_mode=payload.judge_mode,
            simulation_profile=payload.simulation_profile,
            custom_responses=payload.custom_responses,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/runs/compare")
def compare_runs(payload: CompareRunsRequest, request: Request) -> Dict[str, object]:
    db = _get_db(request)
    with db.connect() as conn:
        base_run = conn.execute(
            "SELECT * FROM eval_runs WHERE id = ?", (payload.baseline_run_id,)
        ).fetchone()
        cand_run = conn.execute(
            "SELECT * FROM eval_runs WHERE id = ?", (payload.candidate_run_id,)
        ).fetchone()
        if not base_run or not cand_run:
            raise HTTPException(status_code=404, detail="Baseline or candidate run not found.")
        if base_run["suite_id"] != cand_run["suite_id"]:
            raise HTTPException(
                status_code=400,
                detail="Cannot compare runs from different evaluation suites.",
            )

        base_res = conn.execute(
            """
            SELECT r.*, c.prompt
            FROM eval_results r
            JOIN eval_cases c ON c.id = r.case_id
            WHERE r.run_id = ?
            ORDER BY r.case_id
            """,
            (payload.baseline_run_id,),
        ).fetchall()
        cand_res = conn.execute(
            """
            SELECT r.*, c.prompt
            FROM eval_results r
            JOIN eval_cases c ON c.id = r.case_id
            WHERE r.run_id = ?
            ORDER BY r.case_id
            """,
            (payload.candidate_run_id,),
        ).fetchall()

    base_map = {r["case_id"]: dict(r) for r in base_res}
    cand_map = {r["case_id"]: dict(r) for r in cand_res}
    common_ids = sorted(set(base_map.keys()) & set(cand_map.keys()))
    if not common_ids:
        raise HTTPException(status_code=400, detail="No overlapping test cases between runs.")

    base_scores = [base_map[cid]["overall_score"] for cid in common_ids]
    cand_scores = [cand_map[cid]["overall_score"] for cid in common_ids]

    gate = compare_paired_runs(
        baseline_scores=base_scores,
        candidate_scores=cand_scores,
        candidate_avg_faithfulness=cand_run["avg_faithfulness"],
        candidate_hallucination_rate=cand_run["hallucination_rate"],
        min_faithfulness=payload.min_faithfulness,
        max_hallucination_rate=payload.max_hallucination_rate,
        max_regression_delta=payload.max_regression_delta,
    )

    case_diffs = []
    for cid in common_ids:
        b = base_map[cid]
        c = cand_map[cid]
        case_diffs.append(
            {
                "case_id": cid,
                "prompt": b["prompt"],
                "baseline_overall": b["overall_score"],
                "candidate_overall": c["overall_score"],
                "delta": round(c["overall_score"] - b["overall_score"], 4),
                "baseline_faithfulness": b["faithfulness_score"],
                "candidate_faithfulness": c["faithfulness_score"],
                "baseline_hallucination": bool(b["hallucination_detected"]),
                "candidate_hallucination": bool(c["hallucination_detected"]),
            }
        )

    return {
        "baseline_run": dict(base_run),
        "candidate_run": dict(cand_run),
        "gate": gate,
        "case_diffs": case_diffs,
    }


@router.post("/guardrails/scan", response_model=GuardrailScanResponse)
def scan_guardrails(payload: GuardrailScanRequest, request: Request) -> GuardrailScanResponse:
    t0 = time.perf_counter()
    guard = _guardrails.scan(
        prompt=payload.prompt,
        response=payload.response or "",
        redact_pii=payload.redact_pii,
    )

    eval_dict = None
    if payload.response and payload.retrieved_contexts:
        ev = _evaluator.evaluate(
            prompt=payload.prompt,
            retrieved_contexts=payload.retrieved_contexts,
            response=payload.response,
        )
        eval_dict = {
            "faithfulness_score": ev.faithfulness_score,
            "relevance_score": ev.relevance_score,
            "completeness_score": ev.completeness_score,
            "overall_score": ev.overall_score,
            "hallucination_detected": ev.hallucination_detected,
            "unsupported_claims": ev.unsupported_claims,
            "judge_notes": ev.judge_notes,
        }

    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    db = _get_db(request)
    prompt_hash = hashlib.sha256(payload.prompt.encode("utf-8")).hexdigest()[:16]
    with db.connect() as conn:
        conn.execute(
            """
            INSERT INTO guardrail_logs (
                id, input_hash, injection_risk, pii_count,
                policy_violations, blocked, latency_ms, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                f"grd-{uuid.uuid4().hex[:10]}",
                prompt_hash,
                guard.injection_risk,
                guard.pii_count,
                guard.policy_violations,
                int(guard.blocked),
                latency_ms,
                datetime.now(timezone.utc).isoformat(),
            ),
        )

    return GuardrailScanResponse(
        blocked=guard.blocked,
        injection_risk=guard.injection_risk,
        pii_count=guard.pii_count,
        policy_violations=guard.policy_violations,
        redacted_prompt=guard.redacted_prompt,
        redacted_response=guard.redacted_response,
        findings=guard.findings,
        evaluation=eval_dict,
        latency_ms=latency_ms,
    )


@router.get("/retrieval/benchmark")
def retrieval_benchmark(top_k: int = Query(default=3, ge=1, le=5)) -> Dict[str, object]:
    return {
        "corpus_size": len(_retrieval.docs),
        "top_k": top_k,
        "metrics": _retrieval.run_benchmark(top_k=top_k),
    }


@router.post("/retrieval/search")
def retrieval_search(payload: RetrievalQueryRequest) -> Dict[str, object]:
    t0 = time.perf_counter()
    hits = _retrieval.search(
        query=payload.query, strategy=payload.strategy, top_k=payload.top_k
    )
    return {
        "query": payload.query,
        "strategy": payload.strategy,
        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "results": hits,
    }
