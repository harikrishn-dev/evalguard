"""Statistical Regression Gating Engine: Paired Bootstrap CI, Wilcoxon / Paired t-test, Cohen's d."""
from __future__ import annotations

from typing import Dict, List

import numpy as np
from scipy import stats


def compare_paired_runs(
    baseline_scores: List[float],
    candidate_scores: List[float],
    candidate_avg_faithfulness: float,
    candidate_hallucination_rate: float,
    min_faithfulness: float = 0.75,
    max_hallucination_rate: float = 0.20,
    max_regression_delta: float = -0.03,
    n_bootstrap: int = 2000,
    seed: int = 42,
) -> Dict[str, object]:
    """Perform paired statistical significance testing and emit a CI/CD deployment gate verdict."""
    base = np.asarray(baseline_scores, dtype=np.float64)
    cand = np.asarray(candidate_scores, dtype=np.float64)
    if len(base) == 0 or len(base) != len(cand):
        raise ValueError("Baseline and candidate score arrays must be non-empty and equal length.")

    diffs = cand - base
    mean_delta = float(np.mean(diffs))
    std_diff = float(np.std(diffs, ddof=1)) if len(diffs) > 1 else 0.0
    cohens_d = float(mean_delta / std_diff) if std_diff > 1e-9 else 0.0

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diffs), size=(n_bootstrap, len(diffs)))
    boot_means = np.mean(diffs[idx], axis=1)
    ci_low = float(np.percentile(boot_means, 2.5))
    ci_high = float(np.percentile(boot_means, 97.5))

    non_zero = diffs[np.abs(diffs) > 1e-9]
    if len(non_zero) >= 3:
        try:
            _, p_val = stats.wilcoxon(cand, base, zero_method="wilcox")
            test_name = "wilcoxon_signed_rank"
        except ValueError:
            _, p_val = stats.ttest_rel(cand, base)
            test_name = "paired_t_test"
    elif len(non_zero) >= 2:
        _, p_val = stats.ttest_rel(cand, base)
        test_name = "paired_t_test"
    else:
        p_val = 1.0
        test_name = "insufficient_variance"

    p_value = float(1.0 if np.isnan(p_val) else np.clip(p_val, 0.0, 1.0))
    statistically_significant = p_value < 0.05

    reasons: List[str] = []
    verdict = "PASS"

    if candidate_avg_faithfulness < min_faithfulness:
        verdict = "FAIL"
        reasons.append(
            f"Candidate faithfulness ({candidate_avg_faithfulness:.3f}) below threshold ({min_faithfulness:.2f})."
        )
    if candidate_hallucination_rate > max_hallucination_rate:
        verdict = "FAIL"
        reasons.append(
            f"Candidate hallucination rate ({candidate_hallucination_rate:.1%}) exceeds max ({max_hallucination_rate:.0%})."
        )
    if mean_delta < max_regression_delta and (statistically_significant or ci_high < 0.0):
        verdict = "FAIL"
        reasons.append(
            f"Statistically significant regression of {mean_delta:+.3f} (p={p_value:.4f}, 95% CI [{ci_low:+.3f}, {ci_high:+.3f}])."
        )
    elif mean_delta < 0.0 and verdict != "FAIL":
        verdict = "WARN"
        reasons.append(
            f"Minor non-significant score dip of {mean_delta:+.3f} (p={p_value:.4f}); monitor closely."
        )

    if verdict == "PASS":
        reasons.append(
            f"Candidate meets all quality gates (mean delta {mean_delta:+.3f}, p={p_value:.4f})."
        )

    return {
        "verdict": verdict,
        "mean_delta": round(mean_delta, 4),
        "ci_95_low": round(ci_low, 4),
        "ci_95_high": round(ci_high, 4),
        "p_value": round(p_value, 4),
        "cohens_d": round(cohens_d, 4),
        "statistical_test": test_name,
        "statistically_significant": statistically_significant,
        "reasons": reasons,
    }
