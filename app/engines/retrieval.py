"""Hybrid Retrieval Benchmark Engine: Okapi BM25, TF-IDF Cosine, and Reciprocal Rank Fusion (RRF)."""
from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass
from typing import Dict, List

import numpy as np

from app.engines.evaluator import tokenize


@dataclass(frozen=True)
class CorpusDocument:
    doc_id: str
    title: str
    category: str
    content: str


TECHNICAL_CORPUS: List[CorpusDocument] = [
    CorpusDocument(
        "doc-01",
        "UPI Instant Refund SLA",
        "fintech",
        "Failed UPI transactions are automatically reversed within T+1 business days under NPCI guidelines. Customers receive instant SMS confirmation once settlement completes.",
    ),
    CorpusDocument(
        "doc-02",
        "Credit Card Chargeback Dispute Window",
        "fintech",
        "Cardholders may raise a formal chargeback dispute within 60 calendar days of the statement date. Provisional credit is issued within 7 business days after merchant verification.",
    ),
    CorpusDocument(
        "doc-03",
        "Wire Transfer Daily Limits",
        "fintech",
        "Verified retail accounts have an outbound NEFT and RTGS daily transfer limit of INR 10,00,000. Corporate treasury accounts require dual-approver hardware tokens above INR 25,00,000.",
    ),
    CorpusDocument(
        "doc-04",
        "LLM Prompt Injection Defense",
        "ai_security",
        "Defense against prompt injection requires strict instruction-data separation, input sanitization, output schema validation, and least-privilege tool execution sandboxes.",
    ),
    CorpusDocument(
        "doc-05",
        "Hybrid Retrieval with Reciprocal Rank Fusion",
        "rag_architecture",
        "Combining sparse lexical BM25 with dense or TF-IDF vector search using Reciprocal Rank Fusion (RRF, k=60) improves Recall@5 on queries containing exact IDs, acronyms, and domain terms.",
    ),
    CorpusDocument(
        "doc-06",
        "Chunking Strategy for Technical Docs",
        "rag_architecture",
        "Semantic and recursive character chunking with 400 to 600 tokens and 15% overlap preserves cross-sentence context and reduces retrieval fragmentation compared to naive fixed splits.",
    ),
    CorpusDocument(
        "doc-07",
        "LLM-as-a-Judge Calibration",
        "evaluation",
        "LLM-as-a-Judge pipelines should enforce structured JSON rubrics, pair deterministic claim-grounding checks with model grading, and validate agreement against human-annotated golden sets.",
    ),
    CorpusDocument(
        "doc-08",
        "Statistical Regression Gating in CI/CD",
        "evaluation",
        "Before promoting a new prompt or model version to production, teams run paired bootstrap confidence intervals and Wilcoxon signed-rank tests to block statistically significant accuracy drops.",
    ),
    CorpusDocument(
        "doc-09",
        "PII Redaction & Luhn Validation",
        "ai_security",
        "Automated PII scrubbers mask emails, SSNs, API tokens, and credit card numbers prior to LLM inference. Applying Luhn checksum validation eliminates false positives on random 16-digit order IDs.",
    ),
    CorpusDocument(
        "doc-10",
        "Clinical Prior Authorization Policy",
        "healthcare",
        "Outpatient MRI scans require prior authorization from the medical review board unless ordered in an emergency room. Standard review turnaround is 72 hours; urgent requests take 24 hours.",
    ),
    CorpusDocument(
        "doc-11",
        "Telehealth Prescription Rules",
        "healthcare",
        "Licensed physicians may issue non-controlled maintenance prescriptions after a synchronous video consultation. Schedule II controlled substances require an in-person clinical evaluation.",
    ),
    CorpusDocument(
        "doc-12",
        "HIPAA Audit Log Retention",
        "healthcare",
        "Healthcare platforms must retain immutable access audit logs for electronic protected health information (ePHI) for a minimum of six years under federal compliance rules.",
    ),
    CorpusDocument(
        "doc-13",
        "FastAPI Rate Limiting & Auth",
        "backend",
        "Production FastAPI services protect inference endpoints with sliding-window rate limiters, constant-time API key verification using hmac.compare_digest, and strict Pydantic payload validation.",
    ),
    CorpusDocument(
        "doc-14",
        "Model Drift Detection Metrics",
        "mlops",
        "Population Stability Index (PSI) above 0.25 and Kolmogorov-Smirnov test p-values below 0.05 signal covariate shift in tabular ML pipelines, triggering automated retraining workflows.",
    ),
    CorpusDocument(
        "doc-15",
        "Token Cost Governance & Caching",
        "mlops",
        "Semantic response caching, prompt compression, and tiered model routing cut production LLM inference spend by routing simple classification requests to smaller low-latency models.",
    ),
]

BENCHMARK_QUERIES: List[Dict[str, object]] = [
    {"query": "How many days for failed UPI refund reversal?", "relevant": ["doc-01"]},
    {"query": "credit card chargeback dispute window provisional credit", "relevant": ["doc-02"]},
    {"query": "How does Reciprocal Rank Fusion improve BM25 retrieval?", "relevant": ["doc-05", "doc-06"]},
    {"query": "Luhn checksum false positives credit card PII redaction", "relevant": ["doc-09"]},
    {"query": "Wilcoxon signed-rank paired bootstrap CI/CD regression gate", "relevant": ["doc-08", "doc-07"]},
    {"query": "MRI prior authorization turnaround 72 hours urgent", "relevant": ["doc-10"]},
    {"query": "FastAPI constant time API key hmac rate limiting", "relevant": ["doc-13"]},
    {"query": "PSI covariate shift KS test model drift", "relevant": ["doc-14"]},
]


class HybridRetrievalEngine:
    """In-memory Okapi BM25, TF-IDF Cosine, and Hybrid RRF retrieval engine."""

    def __init__(self, docs: List[CorpusDocument] | None = None) -> None:
        self.docs = docs or TECHNICAL_CORPUS
        self.doc_tokens = [
            tokenize(f"{d.title} {d.category} {d.content}") for d in self.docs
        ]
        self.n_docs = len(self.docs)
        self.avg_dl = float(np.mean([len(t) for t in self.doc_tokens])) if self.docs else 1.0
        self.vocab = sorted({tok for doc in self.doc_tokens for tok in doc})
        self.vocab_idx = {tok: i for i, tok in enumerate(self.vocab)}

        self.df = np.zeros(len(self.vocab), dtype=np.float64)
        for doc in self.doc_tokens:
            for tok in set(doc):
                self.df[self.vocab_idx[tok]] += 1.0

        self.tfidf_idf = np.log((1.0 + self.n_docs) / (1.0 + self.df)) + 1.0
        self.tfidf_matrix = np.zeros((self.n_docs, len(self.vocab)), dtype=np.float64)
        for row_i, doc in enumerate(self.doc_tokens):
            counts = Counter(doc)
            for tok, cnt in counts.items():
                col_i = self.vocab_idx[tok]
                self.tfidf_matrix[row_i, col_i] = (1.0 + math.log(cnt)) * self.tfidf_idf[col_i]
            norm = np.linalg.norm(self.tfidf_matrix[row_i])
            if norm > 0:
                self.tfidf_matrix[row_i] /= norm

        self.bm25_idf = np.log(
            (self.n_docs - self.df + 0.5) / (self.df + 0.5) + 1.0
        )

    def _bm25_scores(self, query: str, k1: float = 1.5, b: float = 0.75) -> np.ndarray:
        q_tokens = tokenize(query)
        scores = np.zeros(self.n_docs, dtype=np.float64)
        for i, doc in enumerate(self.doc_tokens):
            counts = Counter(doc)
            dl = len(doc)
            for tok in q_tokens:
                idx = self.vocab_idx.get(tok)
                if idx is None:
                    continue
                tf = counts.get(tok, 0)
                if tf == 0:
                    continue
                denom = tf + k1 * (1.0 - b + b * (dl / self.avg_dl))
                scores[i] += self.bm25_idf[idx] * ((tf * (k1 + 1.0)) / denom)
        return scores

    def _tfidf_scores(self, query: str) -> np.ndarray:
        q_tokens = tokenize(query)
        q_vec = np.zeros(len(self.vocab), dtype=np.float64)
        counts = Counter(q_tokens)
        for tok, cnt in counts.items():
            idx = self.vocab_idx.get(tok)
            if idx is not None:
                q_vec[idx] = (1.0 + math.log(cnt)) * self.tfidf_idf[idx]
        norm = np.linalg.norm(q_vec)
        if norm == 0:
            return np.zeros(self.n_docs, dtype=np.float64)
        q_vec /= norm
        return self.tfidf_matrix @ q_vec

    def search(
        self, query: str, strategy: str = "hybrid_rrf", top_k: int = 5
    ) -> List[Dict[str, object]]:
        bm25 = self._bm25_scores(query)
        tfidf = self._tfidf_scores(query)

        if strategy == "bm25":
            final_scores = bm25
        elif strategy == "tfidf":
            final_scores = tfidf
        else:
            bm25_order = np.argsort(-bm25)
            tfidf_order = np.argsort(-tfidf)
            rrf = np.zeros(self.n_docs, dtype=np.float64)
            for rank, idx in enumerate(bm25_order, start=1):
                if bm25[idx] > 0:
                    rrf[idx] += 1.0 / (60.0 + rank)
            for rank, idx in enumerate(tfidf_order, start=1):
                if tfidf[idx] > 0:
                    rrf[idx] += 1.0 / (60.0 + rank)
            final_scores = rrf

        ranked = np.argsort(-final_scores)[:top_k]
        results = []
        for rank, idx in enumerate(ranked, start=1):
            doc = self.docs[int(idx)]
            results.append(
                {
                    "rank": rank,
                    "doc_id": doc.doc_id,
                    "title": doc.title,
                    "category": doc.category,
                    "content": doc.content,
                    "score": round(float(final_scores[idx]), 4),
                    "bm25_score": round(float(bm25[idx]), 4),
                    "tfidf_score": round(float(tfidf[idx]), 4),
                }
            )
        return results

    def run_benchmark(self, top_k: int = 3) -> Dict[str, Dict[str, float]]:
        summary: Dict[str, Dict[str, float]] = {}
        for strategy in ("bm25", "tfidf", "hybrid_rrf"):
            recalls, precisions, mrrs, ndcgs = [], [], [], []
            for item in BENCHMARK_QUERIES:
                relevant = set(item["relevant"])
                hits = self.search(str(item["query"]), strategy=strategy, top_k=top_k)
                retrieved_ids = [str(h["doc_id"]) for h in hits]

                rel_hits = [1 if doc_id in relevant else 0 for doc_id in retrieved_ids]
                recalls.append(sum(rel_hits) / len(relevant))
                precisions.append(sum(rel_hits) / top_k)

                rr = 0.0
                for rank, is_rel in enumerate(rel_hits, start=1):
                    if is_rel:
                        rr = 1.0 / rank
                        break
                mrrs.append(rr)

                dcg = sum(
                    rel / math.log2(rank + 1) for rank, rel in enumerate(rel_hits, start=1)
                )
                ideal = sorted([1] * min(len(relevant), top_k), reverse=True)
                idcg = sum(
                    rel / math.log2(rank + 1) for rank, rel in enumerate(ideal, start=1)
                )
                ndcgs.append(dcg / idcg if idcg > 0 else 0.0)

            summary[strategy] = {
                f"recall_at_{top_k}": round(float(np.mean(recalls)), 4),
                f"precision_at_{top_k}": round(float(np.mean(precisions)), 4),
                "mrr": round(float(np.mean(mrrs)), 4),
                f"ndcg_at_{top_k}": round(float(np.mean(ndcgs)), 4),
            }
        return summary
