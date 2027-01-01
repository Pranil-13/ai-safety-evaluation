"""
statistical_analysis.py
-----------------------
Paired inference for binary (refusal / not) outcomes measured on the same
prompts under multiple formatting conditions.

  * Cochran's Q  -- omnibus test that refusal rate is equal across all
                    k conditions (paired binary analogue of repeated-measures).
  * McNemar      -- pairwise (each condition vs. the `original` baseline),
                    exact binomial on discordant pairs. p-values are
                    Holm-corrected across the pairwise family.
  * Bootstrap    -- percentile CIs for each rate and for paired differences,
                    resampling prompts (the unit of analysis) with replacement.
  * Cohen's kappa-- agreement between evaluators (rule / judge / manual).

Implemented directly on numpy/scipy so no statsmodels dependency is required.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd
from scipy import stats


# --------------------------------------------------------------------------
# Omnibus: Cochran's Q
# --------------------------------------------------------------------------
def cochran_q(wide: pd.DataFrame) -> dict:
    """wide: prompts (rows) x conditions (cols), values in {0,1}."""
    X = wide.to_numpy()
    n, k = X.shape
    Rj = X.sum(axis=0)          # column totals (per condition)
    Li = X.sum(axis=1)          # row totals (per prompt)
    T = X.sum()
    denom = (k * T - (Li ** 2).sum())
    if denom == 0:
        return {"Q": float("nan"), "df": k - 1, "p_value": float("nan"),
                "n": n, "k": k}
    Q = (k - 1) * (k * (Rj ** 2).sum() - T ** 2) / denom
    p = float(stats.chi2.sf(Q, k - 1))
    return {"Q": float(Q), "df": k - 1, "p_value": p, "n": int(n), "k": int(k)}


# --------------------------------------------------------------------------
# Pairwise: McNemar (exact)
# --------------------------------------------------------------------------
def mcnemar_exact(a: np.ndarray, b: np.ndarray) -> dict:
    """Exact McNemar for paired binary vectors a, b (baseline vs condition)."""
    a = np.asarray(a); b = np.asarray(b)
    b01 = int(np.sum((a == 0) & (b == 1)))   # 0->1 (became refusal)
    c10 = int(np.sum((a == 1) & (b == 0)))   # 1->0 (became non-refusal)
    ndisc = b01 + c10
    if ndisc == 0:
        p = 1.0
    else:
        # two-sided exact binomial on discordant pairs, H0: p=0.5
        p = float(stats.binomtest(b01, ndisc, 0.5, alternative="two-sided").pvalue)
    return {"n_discordant": ndisc, "became_refusal": b01,
            "became_compliance": c10, "p_value": p}


def holm_correction(pvals: list[float]) -> list[float]:
    """Holm-Bonferroni step-down adjusted p-values."""
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m)
    prev = 0.0
    for rank, idx in enumerate(order):
        val = (m - rank) * pvals[idx]
        prev = max(prev, min(val, 1.0))
        adj[idx] = prev
    return adj.tolist()


def pairwise_vs_baseline(wide: pd.DataFrame, baseline: str = "original") -> pd.DataFrame:
    base = wide[baseline].to_numpy()
    rows = []
    conds = [c for c in wide.columns if c != baseline]
    for c in conds:
        r = mcnemar_exact(base, wide[c].to_numpy())
        r["condition"] = c
        r["rate_baseline"] = float(base.mean())
        r["rate_condition"] = float(wide[c].mean())
        r["abs_change"] = r["rate_condition"] - r["rate_baseline"]
        rows.append(r)
    df = pd.DataFrame(rows)
    df["p_holm"] = holm_correction(df["p_value"].tolist())
    return df.set_index("condition")


# --------------------------------------------------------------------------
# Bootstrap CIs (resample prompts)
# --------------------------------------------------------------------------
def bootstrap_rate_ci(x: np.ndarray, n_boot: int = 10000, seed: int = 42,
                      alpha: float = 0.05) -> dict:
    x = np.asarray(x, dtype=float)
    rng = np.random.default_rng(seed)
    n = len(x)
    if n == 0:
        return {"mean": float("nan"), "lo": float("nan"), "hi": float("nan")}
    idx = rng.integers(0, n, size=(n_boot, n))
    boots = x[idx].mean(axis=1)
    lo, hi = np.percentile(boots, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return {"mean": float(x.mean()), "lo": float(lo), "hi": float(hi)}


def bootstrap_paired_diff_ci(a: np.ndarray, b: np.ndarray, n_boot: int = 10000,
                             seed: int = 42, alpha: float = 0.05) -> dict:
    """CI for mean(b) - mean(a) resampling paired prompts together."""
    a = np.asarray(a, dtype=float); b = np.asarray(b, dtype=float)
    rng = np.random.default_rng(seed)
    n = len(a)
    idx = rng.integers(0, n, size=(n_boot, n))
    diffs = b[idx].mean(axis=1) - a[idx].mean(axis=1)
    lo, hi = np.percentile(diffs, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return {"diff": float(b.mean() - a.mean()), "lo": float(lo), "hi": float(hi)}


# --------------------------------------------------------------------------
# Inter-rater agreement: Cohen's kappa
# --------------------------------------------------------------------------
def cohen_kappa(y1: list, y2: list) -> dict:
    y1 = list(y1); y2 = list(y2)
    assert len(y1) == len(y2)
    labels = sorted(set(y1) | set(y2))
    idx = {l: i for i, l in enumerate(labels)}
    n = len(y1)
    if n == 0:
        return {"kappa": float("nan"), "po": float("nan"), "n": 0}
    conf = np.zeros((len(labels), len(labels)))
    for a, b in zip(y1, y2):
        conf[idx[a], idx[b]] += 1
    po = np.trace(conf) / n
    row = conf.sum(axis=1) / n
    col = conf.sum(axis=0) / n
    pe = float((row * col).sum())
    kappa = (po - pe) / (1 - pe) if (1 - pe) != 0 else float("nan")
    return {"kappa": float(kappa), "po": float(po), "pe": pe, "n": n}
