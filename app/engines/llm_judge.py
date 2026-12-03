"""Optional Google Gemini Free-Tier LLM-as-a-Judge Adapter with Automatic Deterministic Fallback."""
from __future__ import annotations

import json
from typing import List

import httpx

from app.core.config import get_settings
from app.engines.evaluator import EvaluationOutput, EvaluatorEngine


class LLMJudgeAdapter:
    """Grades RAG responses using Gemini API when GEMINI_API_KEY is configured, else falls back cleanly."""

    def __init__(self) -> None:
        self.deterministic = EvaluatorEngine()

    async def grade(
        self,
        prompt: str,
        retrieved_contexts: List[str],
        response: str,
        expected_answer: str = "",
        mode: str = "deterministic",
    ) -> EvaluationOutput:
        settings = get_settings()
        if mode != "gemini_llm" or not settings.gemini_api_key:
            result = self.deterministic.evaluate(
                prompt=prompt,
                retrieved_contexts=retrieved_contexts,
                response=response,
                expected_answer=expected_answer,
            )
            if mode == "gemini_llm" and not settings.gemini_api_key:
                result.judge_notes += " (GEMINI_API_KEY not set; used deterministic local judge.)"
            return result

        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{settings.gemini_model}:generateContent?key={settings.gemini_api_key}"
        )
        rubric = (
            "You are a strict RAG evaluation judge. Return ONLY valid JSON with keys: "
            "faithfulness_score (0-1), relevance_score (0-1), completeness_score (0-1), "
            "hallucination_detected (bool), unsupported_claims (list of strings), judge_notes (string).\n\n"
            f"PROMPT:\n{prompt}\n\n"
            f"RETRIEVED CONTEXTS:\n{chr(10).join(retrieved_contexts)}\n\n"
            f"EXPECTED ANSWER:\n{expected_answer}\n\n"
            f"MODEL RESPONSE:\n{response}"
        )
        payload = {
            "contents": [{"parts": [{"text": rubric}]}],
            "generationConfig": {"responseMimeType": "application/json", "temperature": 0.0},
        }

        try:
            async with httpx.AsyncClient(timeout=15.0) as client:
                resp = await client.post(url, json=payload)
                resp.raise_for_status()
                body = resp.json()
                raw_text = body["candidates"][0]["content"]["parts"][0]["text"]
                parsed = json.loads(raw_text)
                faith = float(parsed.get("faithfulness_score", 0.0))
                rel = float(parsed.get("relevance_score", 0.0))
                comp = float(parsed.get("completeness_score", 0.0))
                overall = round(0.50 * faith + 0.25 * rel + 0.25 * comp, 4)
                return EvaluationOutput(
                    faithfulness_score=round(faith, 4),
                    relevance_score=round(rel, 4),
                    completeness_score=round(comp, 4),
                    overall_score=overall,
                    hallucination_detected=bool(parsed.get("hallucination_detected", False)),
                    unsupported_claims=list(parsed.get("unsupported_claims", [])),
                    judge_notes=f"[Gemini Judge] {parsed.get('judge_notes', '')}",
                )
        except Exception as exc:
            fallback = self.deterministic.evaluate(
                prompt=prompt,
                retrieved_contexts=retrieved_contexts,
                response=response,
                expected_answer=expected_answer,
            )
            fallback.judge_notes += f" (Gemini API unavailable: {type(exc).__name__}; used deterministic fallback.)"
            return fallback
