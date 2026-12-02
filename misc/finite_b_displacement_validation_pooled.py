#!/usr/bin/env python3
"""K-measurement pooled variant of finite_b_displacement_validation.py.

The single-measurement experiment showed that at high occupancy (large
saturated_frac_1), empirical MSE falls well below the exact finite-B theory
curve 2/(c^2 kappa(lambda,B)). That is not a violation of the theory: the
Krichevsky-Trofimov "add-1/2" smoothed ML inversion is *biased* near the
p->0/1 boundary (needed because the raw ML inverse is +-inf there), and the
Cramer-Rao bound only bounds unbiased estimators. A biased estimator can and
does undercut CRB variance by trading it for bias.

This script tests whether that gap is really a finite-sample bias artifact
(and not a flaw in kappa itself) by aggregating K independent local pixel
measurements -- each with the same true lambda, contrast c, and displacement,
as if drawn from K neighboring pixels along a locally-linear edge -- *before*
inversion. Pooling raw bin counts is the correct sufficient-statistic
aggregation: K independent Binomial(B,p) draws sum to a single
Binomial(K*B,p) draw, so the effective bin count becomes K*B and the
KT-smoothing boundary correction (+-0.5 out of K*B instead of out of B)
becomes proportionally negligible. Fisher information adds across the K
measurements, so the theoretical target for the pooled estimator is the
single-measurement curve divided by K:

    Var_exact_pooled   = [2 / (c^2 kappa(lambda,B))] / K
    Var_poisson_pooled = [2 / (c^2 lambda)] / K

Deep single-bin saturation (e.g. B=1, lambda=20, where 1-p ~ 2e-9) is *not*
expected to be fixed by this: pooling K=32-64 identically-saturated pixels
cannot reveal information that isn't there when every pixel is saturated with
overwhelming probability regardless of K. That is itself a useful negative
control confirming the earlier single-measurement collapse was a genuine
information bottleneck, not just a K=1 artifact -- everywhere pooling *can*
plausibly help (moderate occupancy, K*B boundary-hit probability actually
shrinks), it should recover CRB-like agreement; where it can't, the pooled
result should still diverge similarly.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np

from finite_b_displacement_validation import (
    B_VALUES, LAMBDA_VALUES, DEFAULT_C, D_N_TRUE, kappa,
)

SEED = 20260723


def mle_invert_pooled(counts: np.ndarray, n_bins: int) -> np.ndarray:
    """Same KT-smoothed inversion as the single-measurement script, but with
    an effective bin count n_bins = K * B for the pooled statistic."""
    p_hat = (counts.astype(np.float64) + 0.5) / (n_bins + 1)
    return -n_bins * np.log(1.0 - p_hat)


def run_condition_pooled(B: int, lam: float, c: float, K: int,
                          rng: np.random.Generator, n_trials: int,
                          d_n_true: float = D_N_TRUE) -> dict:
    g = c * lam
    lam2_true = lam * (1.0 - c * d_n_true)
    if lam2_true <= 0:
        raise ValueError(f"lam2_true={lam2_true} <= 0 for B={B}, lambda={lam}, c={c}")

    n_bins = K * B
    p1 = -np.expm1(-lam / B)
    p2 = -np.expm1(-lam2_true / B)

    # Pool K independent local pixels: sum of K iid Binomial(B,p) == Binomial(K*B,p).
    counts1 = rng.binomial(n_bins, p1, size=n_trials)
    counts2 = rng.binomial(n_bins, p2, size=n_trials)

    lam_hat1 = mle_invert_pooled(counts1, n_bins) / K  # back to per-measurement lambda scale
    lam_hat2 = mle_invert_pooled(counts2, n_bins) / K

    dn_hat = -(lam_hat2 - lam_hat1) / g

    mse = float(np.mean((dn_hat - d_n_true) ** 2))
    sample_var = float(np.var(dn_hat, ddof=1))
    bias = float(np.mean(dn_hat) - d_n_true)

    var_exact_theory = (2.0 / (c**2 * kappa(lam, B))) / K
    var_poisson_theory = (2.0 / (c**2 * lam)) / K

    return {
        "B": B, "lambda": lam, "c": c, "K": K, "lambda_over_B": lam / B,
        "empirical_mse": mse,
        "empirical_sample_var": sample_var,
        "empirical_bias2": bias**2,
        "var_exact_theory_pooled": var_exact_theory,
        "var_poisson_theory_pooled": var_poisson_theory,
        "kappa": float(kappa(lam, B)),
        "boundary_hit_frac_1": float(np.mean((counts1 == n_bins) | (counts1 == 0))),
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out-dir", type=Path,
                    default=ROOT / "runs" / "finite_b_displacement_validation")
    p.add_argument("--k-values", type=int, nargs="+", default=[32, 64])
    p.add_argument("--n-trials", type=int, default=50_000)
    p.add_argument("--c", type=float, default=DEFAULT_C)
    args = p.parse_args()

    rng = np.random.default_rng(SEED)
    records = []
    for K in args.k_values:
        for B in B_VALUES:
            for lam in LAMBDA_VALUES:
                rec = run_condition_pooled(B, lam, args.c, K, rng, n_trials=args.n_trials)
                records.append(rec)
                ratio_exact = rec["empirical_mse"] / rec["var_exact_theory_pooled"]
                ratio_poisson = rec["empirical_mse"] / rec["var_poisson_theory_pooled"]
                print(f"K={K:2d} B={B} lambda={lam:6.2f} lam/B={rec['lambda_over_B']:6.3f}  "
                      f"MSE={rec['empirical_mse']:.4g}  exact/K={rec['var_exact_theory_pooled']:.4g}  "
                      f"poisson/K={rec['var_poisson_theory_pooled']:.4g}  "
                      f"emp/exact={ratio_exact:.3f}  emp/poisson={ratio_poisson:.3f}  "
                      f"boundary_hit={rec['boundary_hit_frac_1']:.4f}", flush=True)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_path = args.out_dir / "results_pooled.json"
    with open(out_path, "w") as f:
        json.dump({"records": records, "seed": SEED, "n_trials": args.n_trials,
                    "d_n_true": D_N_TRUE, "c": args.c, "k_values": args.k_values}, f, indent=2)
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
