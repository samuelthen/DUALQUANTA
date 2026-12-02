#!/usr/bin/env python3
"""Synthetic validation of the finite-B detectability factor kappa(lambda, B).

This is a controlled displacement-estimation experiment, independent of any
trained network or real dataset. It directly tests the theoretical claim
behind D_align = c^2 * d_n^2 * kappa(lambda, B): that the *information*
available for normal-displacement estimation from a B-bin accumulated-Bernoulli
(quanta/SPAD) pixel is governed by

    kappa(lambda, B) = lambda^2 / (B * (exp(lambda/B) - 1))

rather than by the naive Poisson (mean == variance) approximation, which would
predict information growing like lambda regardless of B.

Derivation of the per-pixel estimator variance
-----------------------------------------------
A B-bin SPAD pixel with per-frame mean flux lambda has each bin fire
independently with probability p = 1 - exp(-lambda/B) (Poisson thinning). The
per-bin Fisher information for lambda is

    I_bin(lambda) = (dp/dlambda)^2 / (p (1-p)) = 1 / (B^2 (exp(lambda/B) - 1))

so the whole-pixel Fisher information over B bins is

    I(lambda) = B * I_bin(lambda) = 1 / (B (exp(lambda/B) - 1)) = kappa(lambda,B) / lambda^2

giving the Cramer-Rao bound Var(lambda_hat) >= 1 / I(lambda) = B (exp(lambda/B) - 1).

For a local 1D edge with relative contrast c = |grad(lambda)| / lambda (so the
analytic gradient is g = c * lambda), a small normal displacement d_n shifts
the local flux by -d_n * g to first order. Given two independent flux
estimates (reference lambda_hat_1 at lambda, and "shifted" lambda_hat_2 at
lambda*(1 - c*d_n)), the plug-in estimator

    d_n_hat = -(lambda_hat_2 - lambda_hat_1) / g

has, by the delta method / independence of the two frames,

    Var(d_n_hat) ~= (Var(lambda_hat_1) + Var(lambda_hat_2)) / g^2
                 ~= 2 * B (exp(lambda/B)-1) / (c*lambda)^2
                  = 2 / (c^2 * kappa(lambda, B))                    [exact, finite-B]

The naive Poisson approximation instead assumes Var(lambda_hat) ~= lambda
(ignores bin quantization / saturation), giving

    Var(d_n_hat) ~= 2 / (c^2 * lambda)                              [Poisson approx]

This script simulates the actual B-bin Bernoulli acquisitions (no shortcuts),
estimates d_n via the plug-in estimator above with a real MLE inversion of the
binomial counts, and compares empirical Monte-Carlo displacement variance to
both theoretical curves across B in {1,2,4,7} and lambda in
{0.5,1,3.25,7,11,20}.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

B_VALUES = [1, 2, 4, 7]
LAMBDA_VALUES = [0.5, 1, 3.25, 7, 11, 20]
DEFAULT_C = 0.25
D_N_TRUE = 0.15
N_TRIALS = 500_000
SEED = 20260722


def kappa(lam: float, B: int) -> float:
    x = lam / B
    return lam**2 / (B * np.expm1(x))


def mle_invert(counts: np.ndarray, B: int) -> np.ndarray:
    """Bias-corrected ML flux estimate from B-bin binomial counts.

    The exact ML inverse of p = 1 - exp(-lambda/B) is undefined at the two
    boundary outcomes k=0 (never fired, p_hat=0) and k=B (always fired,
    p_hat=1). We use the standard Krichevsky-Trofimov / Laplace "add-1/2"
    smoothed probability p_hat = (k+0.5)/(B+1) instead of clipping k directly:
    clipping k to [0.5, B-0.5] degenerates to a single point when B=1 (both
    bounds equal 0.5), silently destroying all information for the single-bin
    case. The KT smoothing stays non-degenerate for every B >= 1 and reduces
    to the exact ML inverse in the interior for large B.
    """
    p_hat = (counts.astype(np.float64) + 0.5) / (B + 1)
    return -B * np.log(1.0 - p_hat)


def run_condition(B: int, lam: float, c: float, rng: np.random.Generator,
                   n_trials: int = N_TRIALS, d_n_true: float = D_N_TRUE) -> dict:
    g = c * lam
    lam2_true = lam * (1.0 - c * d_n_true)
    if lam2_true <= 0:
        raise ValueError(f"lam2_true={lam2_true} <= 0 for B={B}, lambda={lam}, c={c}")

    p1 = -np.expm1(-lam / B)
    p2 = -np.expm1(-lam2_true / B)

    counts1 = rng.binomial(B, p1, size=n_trials)
    counts2 = rng.binomial(B, p2, size=n_trials)

    lam_hat1 = mle_invert(counts1, B)
    lam_hat2 = mle_invert(counts2, B)

    dn_hat = -(lam_hat2 - lam_hat1) / g

    mse = float(np.mean((dn_hat - d_n_true) ** 2))
    sample_var = float(np.var(dn_hat, ddof=1))
    bias = float(np.mean(dn_hat) - d_n_true)

    var_exact_theory = 2.0 / (c**2 * kappa(lam, B))
    var_poisson_theory = 2.0 / (c**2 * lam)

    return {
        "B": B, "lambda": lam, "c": c, "lambda_over_B": lam / B,
        "empirical_mse": mse,
        "empirical_sample_var": sample_var,
        "empirical_bias": bias,
        "var_exact_theory": var_exact_theory,
        "var_poisson_theory": var_poisson_theory,
        "kappa": float(kappa(lam, B)),
        "saturated_frac_1": float(np.mean(counts1 == B)),
        "zero_frac_1": float(np.mean(counts1 == 0)),
    }


def make_figure(records: list[dict], out_path: Path, c: float) -> None:
    fig, axes = plt.subplots(1, len(B_VALUES), figsize=(4.2 * len(B_VALUES), 3.6),
                              sharey=False, layout="constrained")
    for ax, B in zip(axes, B_VALUES):
        rows = [r for r in records if r["B"] == B and r["c"] == c]
        rows.sort(key=lambda r: r["lambda"])
        lam = np.array([r["lambda"] for r in rows])
        emp = np.array([r["empirical_mse"] for r in rows])
        exact = np.array([r["var_exact_theory"] for r in rows])
        poiss = np.array([r["var_poisson_theory"] for r in rows])

        ax.plot(lam, poiss, "--", color="#94a3b8", linewidth=1.8, label="Poisson approx: 2/(c^2 lambda)")
        ax.plot(lam, exact, "-", color="#2563eb", linewidth=2.0, label="Exact finite-B: 2/(c^2 kappa)")
        ax.plot(lam, emp, "o", color="#dc2626", markersize=6, label="Empirical MSE (MC)")
        ax.set_yscale("log")
        ax.set_xlabel(r"$\lambda$ (mean photons/frame)")
        ax.set_title(f"B = {B}")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        if B == B_VALUES[0]:
            ax.set_ylabel(r"$d_n$ estimation variance / MSE")
    axes[-1].legend(frameon=False, fontsize=8, loc="upper right")
    fig.suptitle(f"Finite-B vs. Poisson displacement-variance validation (c={c})")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out-dir", type=Path, default=ROOT / "runs" / "finite_b_displacement_validation")
    p.add_argument("--n-trials", type=int, default=N_TRIALS)
    p.add_argument("--extra-c", type=float, nargs="*", default=[0.10, 0.40],
                    help="additional contrast values for a c^2-scaling sanity check")
    args = p.parse_args()

    rng = np.random.default_rng(SEED)
    c_values = [DEFAULT_C] + list(args.extra_c)

    records = []
    for c in c_values:
        for B in B_VALUES:
            for lam in LAMBDA_VALUES:
                rec = run_condition(B, lam, c, rng, n_trials=args.n_trials)
                records.append(rec)
                print(f"c={c:.2f} B={B} lambda={lam:6.2f}  "
                      f"empirical_mse={rec['empirical_mse']:.5g}  "
                      f"exact_theory={rec['var_exact_theory']:.5g}  "
                      f"poisson_theory={rec['var_poisson_theory']:.5g}  "
                      f"ratio_emp/exact={rec['empirical_mse']/rec['var_exact_theory']:.3f}  "
                      f"ratio_emp/poisson={rec['empirical_mse']/rec['var_poisson_theory']:.3f}",
                      flush=True)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    with open(args.out_dir / "results.json", "w") as f:
        json.dump({"records": records, "seed": SEED, "n_trials": args.n_trials,
                    "d_n_true": D_N_TRUE, "c_values": c_values}, f, indent=2)

    make_figure(records, args.out_dir / "finite_b_vs_poisson.png", c=DEFAULT_C)
    print(f"\nSaved: {args.out_dir / 'results.json'}")
    print(f"Saved: {args.out_dir / 'finite_b_vs_poisson.png'}")


if __name__ == "__main__":
    main()
