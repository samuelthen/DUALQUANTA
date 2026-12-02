#!/usr/bin/env python3
"""Spatial-patch displacement validation for kappa(lambda, B) (redesign).

The earlier scalar experiment (finite_b_displacement_validation*.py) pooled K
identical-lambda measurements into one effective Binomial(K*B,p) count, then
inverted a single scalar flux and converted it to displacement via a known
contrast. That is a reparameterized scalar intensity-estimation problem: it
tests that the accumulated-Bernoulli likelihood correctly recovers its own
Fisher information, not that spatial photon-counting data carries the
displacement information the paper's D_align formula assigns to it. This
script fixes that: it builds an actual N-pixel spatial patch with a
*known* intensity profile, simulates *independent, non-pooled* per-pixel
photon-counting measurements, and estimates displacement directly by
maximizing the exact joint spatial likelihood over a 1D shift grid -- never
estimating per-pixel flux as an intermediate step.

Signal model
------------
    lambda_i(d) = lambda_bar * exp(c * (x_i - d)),   i = 1..N

chosen because (1/lambda_i) d(lambda_i)/dd = -c exactly: the relative
contrast is controlled exactly, matching the paper's definition
c = |grad(lambda)| / lambda.

Per-pixel measurement: C_i ~ Binomial(B, 1 - exp(-lambda_i(d*)/B)), drawn
independently per pixel (not pooled).

Estimator: d_hat = argmax_d sum_i log P(C_i | lambda_i(d), B), evaluated on a
fine grid over d in [-0.5, 0.5]. This is a true displacement estimator: the
per-pixel flux never appears as an explicit intermediate quantity.

Theoretical comparison
----------------------
    J_d_exact   = sum_i c^2 * kappa(lambda_i(d*), B)     (exact finite-B)
    J_d_poisson = sum_i c^2 * lambda_i(d*)                (Poisson approx)
    Var(d_hat) >= 1 / J_d   (Cramer-Rao bound for either model)

Grid: lambda_bar in {0.5, 1, 3.25, 7, 11, 14} at B=7 (the paper's operating
point). 14 is included specifically to probe the post-peak turnover
(lambda*/B = 1.5936*7 ~= 11.2, so 14 sits past the information peak); 20 is
deliberately excluded per the follow-up discussion -- deep saturation makes
the *estimator* (not just the sensor) unreliable, which would conflate
estimator degeneracy with the phenomenon under test. Every lambda=14 result
is only reported if it passes explicit validity diagnostics (see
`diagnostics()`): otherwise it is flagged invalid and excluded from any
"information collapses" claim, with only the theoretical curve shown beyond
that point.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np

SEED = 20260723
N_PIXELS = 16
D_STAR = 0.2
B_MAIN = 7
LAMBDA_GRID_MAIN = [0.5, 1.0, 3.25, 7.0, 11.0, 14.0]
C_VALUES = [0.10, 0.25]
N_TRIALS = 20_000
N_GRID_POINTS = 2001
GRID_SIGMA_COVERAGE = 8.0   # +/- this many theoretical sigma
GRID_HALFWIDTH_CAP = 20.0  # pixels

# validity thresholds for the "beyond-peak" points (see docstring)
BIAS2_OVER_MSE_MAX = 0.10
BOUNDARY_HIT_MAX = 0.01


def kappa(lam: np.ndarray, B: int) -> np.ndarray:
    return lam**2 / (B * np.expm1(lam / B))


def pixel_positions(n: int) -> np.ndarray:
    return np.arange(n) - (n - 1) / 2.0


def adaptive_d_grid(var_exact: float, var_poisson: float,
                     n_points: int = N_GRID_POINTS) -> np.ndarray:
    """Search grid wide enough (in theoretical-sigma units) to avoid clipping
    the estimator distribution against the grid boundary, capped so the grid
    doesn't become absurd for very-low-information conditions."""
    sigma = np.sqrt(max(var_exact, var_poisson))
    halfwidth = min(GRID_HALFWIDTH_CAP, max(0.5, GRID_SIGMA_COVERAGE * sigma))
    return np.linspace(-halfwidth, halfwidth, n_points)


def run_condition(lambda_bar: float, c: float, B: int, n_trials: int,
                   rng: np.random.Generator, n_pixels: int = N_PIXELS,
                   d_star: float = D_STAR, return_d_hat: bool = False) -> dict:
    x = pixel_positions(n_pixels)
    lam_true = lambda_bar * np.exp(c * (x - d_star))          # (N,)
    p_true = -np.expm1(-lam_true / B)                          # (N,)

    J_exact = float(np.sum(c**2 * kappa(lam_true, B)))
    J_poisson = float(np.sum(c**2 * lam_true))
    d_grid = adaptive_d_grid(1.0 / J_exact, 1.0 / J_poisson)

    counts = rng.binomial(B, p_true, size=(n_trials, n_pixels))  # (trials, N)

    lam_grid = lambda_bar * np.exp(c * (x[None, :] - d_grid[:, None]))  # (n_d, N)
    p_grid = -np.expm1(-lam_grid / B)
    logp = np.log(np.clip(p_grid, 1e-300, 1.0))
    log1mp = np.log(np.clip(1.0 - p_grid, 1e-300, 1.0))

    # L[trial, d_idx] = sum_i C_i*log p_i(d) + (B-C_i)*log(1-p_i(d))
    L = counts @ logp.T + (B - counts) @ log1mp.T               # (trials, n_d)
    idx = np.argmax(L, axis=1)
    d_hat = d_grid[idx]

    bias = float(np.mean(d_hat) - d_star)
    var = float(np.var(d_hat, ddof=1))
    mse = float(np.mean((d_hat - d_star) ** 2))
    boundary_hit = float(np.mean((idx == 0) | (idx == len(d_grid) - 1)))

    bias2_over_mse = (bias**2 / mse) if mse > 0 else float("nan")
    valid = (bias2_over_mse < BIAS2_OVER_MSE_MAX) and (boundary_hit < BOUNDARY_HIT_MAX)

    return {
        "lambda_bar": lambda_bar, "c": c, "B": B, "n_pixels": n_pixels,
        "lambda_over_B_at_center": lambda_bar / B,
        "empirical_bias": bias,
        "empirical_var": var,
        "empirical_mse": mse,
        "bias2_over_mse": bias2_over_mse,
        "boundary_hit_frac": boundary_hit,
        "var_exact_theory": 1.0 / J_exact,
        "var_poisson_theory": 1.0 / J_poisson,
        "J_exact": J_exact,
        "J_poisson": J_poisson,
        "grid_halfwidth": float(d_grid[-1]),
        "valid": bool(valid),
        **({"d_hat": d_hat} if return_d_hat else {}),
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out-dir", type=Path,
                    default=ROOT / "runs" / "finite_b_spatial_displacement")
    p.add_argument("--n-trials", type=int, default=N_TRIALS)
    p.add_argument("--lambda-grid", type=float, nargs="+", default=LAMBDA_GRID_MAIN)
    p.add_argument("--extra-b", type=int, nargs="*", default=[],
                    help="additional B values for supplement runs (main paper uses B=7 only)")
    args = p.parse_args()

    rng = np.random.default_rng(SEED)
    b_values = [B_MAIN] + list(args.extra_b)

    records = []
    for B in b_values:
        for c in C_VALUES:
            for lam in args.lambda_grid:
                rec = run_condition(lam, c, B, args.n_trials, rng)
                records.append(rec)
                flag = "" if rec["valid"] else "  [INVALID: estimator degenerate, do not use for collapse claim]"
                print(f"B={B} c={c:.2f} lambda_bar={lam:6.2f} (lam/B={rec['lambda_over_B_at_center']:.3f})  "
                      f"emp_var={rec['empirical_var']:.5g} emp_mse={rec['empirical_mse']:.5g} "
                      f"bias={rec['empirical_bias']:.4g}  exact_th={rec['var_exact_theory']:.5g} "
                      f"poisson_th={rec['var_poisson_theory']:.5g}  "
                      f"emp/exact={rec['empirical_mse']/rec['var_exact_theory']:.3f} "
                      f"emp/poisson={rec['empirical_mse']/rec['var_poisson_theory']:.3f}  "
                      f"bias2/mse={rec['bias2_over_mse']:.4f} boundary_hit={rec['boundary_hit_frac']:.4f}{flag}",
                      flush=True)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_path = args.out_dir / "results.json"
    with open(out_path, "w") as f:
        json.dump({"records": records, "seed": SEED, "n_trials": args.n_trials,
                    "n_pixels": N_PIXELS, "d_star": D_STAR}, f, indent=2)
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
