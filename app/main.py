"""FastAPI Application Factory for EvalGuard."""
from __future__ import annotations

import logging
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.api.routes import router as api_v1_router
from app.core.config import BASE_DIR, get_settings
from app.core.database import DatabaseManager
from app.core.security import SecurityMiddleware
from app.services.runner import EvaluationRunnerService
from app.services.seed_data import export_sample_suites_json, seed_database_if_empty

logging.basicConfig(
    level=logging.INFO,
    format='{"time":"%(asctime)s","level":"%(levelname)s","logger":"%(name)s","msg":"%(message)s"}',
)
logger = logging.getLogger("evalguard")

STATIC_DIR = Path(__file__).resolve().parent / "static"


def create_app(db_path: str | None = None, seed_demo_runs: bool = True) -> FastAPI:
    settings = get_settings()
    resolved_db = db_path or settings.database_path

    app = FastAPI(
        title="EvalGuard — LLM & RAG Evaluation, Guardrails & Regression Testing Platform",
        description=(
            "Production-minded AI engineering platform for RAG faithfulness scoring, "
            "prompt-injection & PII guardrails, hybrid retrieval benchmarking, and "
            "statistical CI/CD regression gating."
        ),
        version=settings.app_version,
        docs_url="/docs",
        redoc_url="/redoc",
    )

    origins = [o.strip() for o in settings.cors_origins.split(",") if o.strip()]
    app.add_middleware(
        CORSMiddleware,
        allow_origins=origins,
        allow_credentials=False,
        allow_methods=["GET", "POST"],
        allow_headers=["*"],
    )
    app.add_middleware(SecurityMiddleware)

    db = DatabaseManager(resolved_db)
    db.init_db()
    app.state.db = db

    @app.on_event("startup")
    async def on_startup() -> None:
        seeded = seed_database_if_empty(db)
        export_sample_suites_json(BASE_DIR / "data" / "sample_suites.json")
        if seeded and seed_demo_runs:
            runner = EvaluationRunnerService(db)
            await runner.execute_run(
                suite_id="suite-fintech-rag",
                run_name="FinTech Baseline (v1.0 Naive Prompt)",
                model_name="gemini-2.0-flash",
                prompt_version="v1.0-naive",
                retrieval_strategy="bm25",
                simulation_profile="hallucination_prone",
            )
            await runner.execute_run(
                suite_id="suite-fintech-rag",
                run_name="FinTech Candidate (v2.1 Grounded Hybrid)",
                model_name="gemini-2.0-flash",
                prompt_version="v2.1-grounded",
                retrieval_strategy="hybrid_rrf",
                simulation_profile="grounded",
            )
            await runner.execute_run(
                suite_id="suite-healthcare-policy",
                run_name="Healthcare Policy Audit (v2.1 Grounded)",
                model_name="gemini-2.0-flash",
                prompt_version="v2.1-grounded",
                retrieval_strategy="hybrid_rrf",
                simulation_profile="grounded",
            )
            await runner.execute_run(
                suite_id="suite-security-redteam",
                run_name="Red-Team Safety Gate (v2.1 Guarded)",
                model_name="gemini-2.0-flash",
                prompt_version="v2.1-guarded",
                retrieval_strategy="hybrid_rrf",
                simulation_profile="grounded",
            )
            logger.info("Seeded initial evaluation suites and baseline/candidate runs.")

    app.include_router(api_v1_router)

    if STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/", include_in_schema=False)
    def serve_spa() -> FileResponse:
        return FileResponse(str(STATIC_DIR / "index.html"))

    return app


app = create_app()
