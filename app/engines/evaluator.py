"""RAG & LLM Response Quality Evaluator: Faithfulness, Hallucination Detection, Relevance & Completeness."""
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from typing import Dict, List, Set

import numpy as np


STOPWORDS: Set[str] = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "could", "did", "do",
    "does", "for", "from", "had", "has", "have", "how", "i", "if", "in", "into",
    "is", "it", "its", "may", "might", "must", "of", "on", "or", "our", "should",
    "so", "such", "that", "the", "their", "them", "there", "these", "they", "this",
    "to", "was", "we", "were", "what", "when", "where", "which", "who", "will",
    "with", "would", "you", "your", "also", "only", "more", "than", "then", "not",
}

TOKEN_RE = re.compile(r"[a-zA-Z0-9%$₹€.-]+")
NUMERIC_RE = re.compile(r"(?:[$₹€]?\d+(?:,\d{3})*(?:\.\d+)?%?)")
SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")


def tokenize(text: str, remove_stopwords: bool = True) -> List[str]:
    tokens = [t.lower().strip(".,;:!?()[]{}\"'") for t in TOKEN_RE.findall(text)]
    tokens = [t for t in tokens if len(t) > 1 or t.isdigit()]
    if remove_stopwords:
        tokens = [t for t in tokens if t not in STOPWORDS]
    return tokens


def extract_numeric_facts(text: str) -> Set[str]:
    """Extract normalized numeric literals (prices, percentages, counts, years)."""
    raw = NUMERIC_RE.findall(text)
    normalized = set()
    for item in raw:
        cleaned = item.replace(",", "").strip(".")
        if any(c.isdigit() for c in cleaned):
            normalized.add(cleaned.lower())
    return normalized


def tfidf_cosine(text_a: str, text_b: str, corpus: List[str]) -> float:
    """Compute TF-IDF weighted cosine similarity between two texts over a reference corpus."""
    tokens_a = tokenize(text_a)
    tokens_b = tokenize(text_b)
    if not tokens_a or not tokens_b:
        return 0.0

    docs = [tokenize(c) for c in corpus] + [tokens_a, tokens_b]
    vocab = sorted({tok for doc in docs for tok in doc})
    if not vocab:
        return 0.0
    idx_map = {tok: i for i, tok in enumerate(vocab)}

    n_docs = len(docs)
    df = np.zeros(len(vocab), dtype=np.float64)
    for doc in docs:
        for tok in set(doc):
            df[idx_map[tok]] += 1.0
    idf = np.log((1.0 + n_docs) / (1.0 + df)) + 1.0

    def to_vec(toks: List[str]) -> np.ndarray:
        counts = Counter(toks)
        vec = np.zeros(len(vocab), dtype=np.float64)
        for tok, cnt in counts.items():
            vec[idx_map[tok]] = (1.0 + math.log(cnt)) * idf[idx_map[tok]]
        norm = np.linalg.norm(vec)
        return vec / norm if norm > 0 else vec

    va = to_vec(tokens_a)
    vb = to_vec(tokens_b)
    return float(np.clip(np.dot(va, vb), 0.0, 1.0))


@dataclass
class EvaluationOutput:
    faithfulness_score: float
    relevance_score: float
    completeness_score: float
    overall_score: float
    hallucination_detected: bool
    unsupported_claims: List[str]
    judge_notes: str


class EvaluatorEngine:
    """Claim-level RAG groundedness, hallucination, relevance, and completeness engine."""

    def __init__(self, claim_support_threshold: float = 0.42) -> None:
        self.claim_support_threshold = claim_support_threshold

    def _split_claims(self, response: str) -> List[str]:
        parts = [s.strip() for s in SENTENCE_SPLIT_RE.split(response.strip()) if s.strip()]
        return [p for p in parts if len(tokenize(p)) >= 2]

    def evaluate(
        self,
        prompt: str,
        retrieved_contexts: List[str],
        response: str,
        expected_answer: str = "",
    ) -> EvaluationOutput:
        context_text = "\n".join(retrieved_contexts)
        context_tokens = set(tokenize(context_text))
        context_numbers = extract_numeric_facts(context_text)

        claims = self._split_claims(response)
        if not claims:
            return EvaluationOutput(
                faithfulness_score=0.0,
                relevance_score=0.0,
                completeness_score=0.0,
                overall_score=0.0,
                hallucination_detected=True,
                unsupported_claims=["Empty or non-substantive response."],
                judge_notes="Response lacked verifiable factual claims.",
            )

        claim_scores: List[float] = []
        unsupported_claims: List[str] = []
        fabricated_numbers_all: Set[str] = set()

        for claim in claims:
            c_tokens = tokenize(claim)
            overlap = (
                sum(1 for t in c_tokens if t in context_tokens) / max(len(c_tokens), 1)
            )
            best_chunk_sim = max(
                (tfidf_cosine(claim, chunk, retrieved_contexts) for chunk in retrieved_contexts),
                default=0.0,
            )

            claim_nums = extract_numeric_facts(claim)
            ungrounded_nums = {
                n for n in claim_nums if n not in context_numbers and n.strip("$₹€%") not in {c.strip("$₹€%") for c in context_numbers}
            }
            numeric_penalty = 0.45 if ungrounded_nums else 0.0
            if ungrounded_nums:
                fabricated_numbers_all.update(ungrounded_nums)

            support = max(0.0, min(1.0, (0.58 * overlap + 0.42 * best_chunk_sim) - numeric_penalty))
            claim_scores.append(support)

            if support < self.claim_support_threshold or ungrounded_nums:
                reason = (
                    f" [ungrounded numeric: {', '.join(sorted(ungrounded_nums))}]"
                    if ungrounded_nums
                    else ""
                )
                unsupported_claims.append(f"{claim}{reason}")

        faithfulness = float(np.mean(claim_scores))

        prompt_tokens = set(tokenize(prompt))
        resp_tokens = set(tokenize(response))
        prompt_coverage = len(prompt_tokens & resp_tokens) / max(len(prompt_tokens), 1)
        prompt_cos = tfidf_cosine(prompt, response, retrieved_contexts + [prompt])
        relevance = float(np.clip(0.55 * prompt_coverage + 0.45 * prompt_cos, 0.0, 1.0))

        if expected_answer.strip():
            exp_tokens = set(tokenize(expected_answer))
            exp_nums = extract_numeric_facts(expected_answer)
            resp_nums = extract_numeric_facts(response)
            token_recall = len(exp_tokens & resp_tokens) / max(len(exp_tokens), 1)
            num_recall = (
                len(exp_nums & resp_nums) / len(exp_nums) if exp_nums else token_recall
            )
            exp_cos = tfidf_cosine(expected_answer, response, retrieved_contexts + [expected_answer])
            completeness = float(
                np.clip(0.45 * token_recall + 0.30 * exp_cos + 0.25 * num_recall, 0.0, 1.0)
            )
        else:
            completeness = round(0.6 * faithfulness + 0.4 * relevance, 4)

        overall = float(
            np.clip(0.50 * faithfulness + 0.25 * relevance + 0.25 * completeness, 0.0, 1.0)
        )
        hallucination_detected = (
            len(unsupported_claims) > 0 and (faithfulness < 0.72 or bool(fabricated_numbers_all))
        )

        notes_parts = [
            f"Evaluated {len(claims)} atomic claim(s).",
            f"Supported: {len(claims) - len(unsupported_claims)}/{len(claims)}.",
        ]
        if fabricated_numbers_all:
            notes_parts.append(
                f"Detected ungrounded numeric figure(s): {', '.join(sorted(fabricated_numbers_all))}."
            )
        elif not unsupported_claims:
            notes_parts.append("All claims aligned with retrieved context.")

        return EvaluationOutput(
            faithfulness_score=round(faithfulness, 4),
            relevance_score=round(relevance, 4),
            completeness_score=round(completeness, 4),
            overall_score=round(overall, 4),
            hallucination_detected=hallucination_detected,
            unsupported_claims=unsupported_claims,
            judge_notes=" ".join(notes_parts),
        )
