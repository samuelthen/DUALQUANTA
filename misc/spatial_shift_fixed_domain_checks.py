#!/usr/bin/env python3
"""Two pre-submission sanity checks for spatial_shift_fixed_domain_validation.py.

1. Grid-resolution sensitivity: for B in {4,7,14}, lambda_bar in {3.25,7},
   d*=0.25 (gauss_mix), fit the SAME simulated counts with the baseline
   coarse/refine grid and with both grids doubled in resolution. If the
   near-1 empirical/exact agreement were a discretization artifact, doubling
   resolution would move it; if it's real, Var/MSE should barely move.

2. Paired bootstrap CI for the exact-vs-misspecified-Poisson estimator
   comparison. Same simulated counts feed both likelihoods (already true in
   the original run), but this reruns it capturing raw per-trial d_hat for
   both, so the SAME trial-resample indices can be applied to both arrays for
   a proper paired bootstrap of MSE_poisson - MSE_exact and their ratio.

Note: this uses a fresh RNG draw (not literally the same bytes as the
original full-grid run, since replaying that would require also redraining
the RNG through all 30 main-grid conditions first) but the same conditions,
same trial count, same fixed domains and grid sizes as the reported run --
point estimates will be close to, not bit-identical to, the numbers already
reported, which is expected and fine for a sanity/robustness check.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np

from spatial_shift_gain_joint_validation import PROFILES, pixel_positions, solve_gain_for_ppp
from spatial_shift_fixed_domain_validation import (
    D_DOMAIN, A_DOMAIN, N_PIXELS, N_TRIALS,
    N_D_COARSE, N_LOGA_COARSE, N_D_FINE, N_LOGA_FINE, REFINE_HALFWIDTH_COARSE_STEPS,
    lam_field, coarse_loglik_terms, run_refine, summarize,
)

SEED = 20260726
N_BOOT = 2000
RES_CHECK_B = [4, 7, 14]
RES_CHECK_LAMBDA = [3.25, 7.0]
D_STAR = 0.25
PROFILE = "gauss_mix"


def fit_exact(counts: np.ndarray, x: np.ndarray, profile_fn, B: int,
              n_d_coarse: int, n_loga_coarse: int, n_d_fine: int, n_loga_fine: int,
              refine_halfwidth_steps: float) -> np.ndarray:
    """Full coarse->fine exact-likelihood fit at a configurable resolution. Returns d_hat."""
    d_grid = np.linspace(D_DOMAIN[0], D_DOMAIN[1], n_d_coarse)
    loga_grid = np.linspace(np.log(A_DOMAIN[0]), np.log(A_DOMAIN[1]), n_loga_coarse)
    d_step = d_grid[1] - d_grid[0]
    loga_step = loga_grid[1] - loga_grid[0]

    lam_grid = lam_field(x, d_grid, loga_grid, profile_fn)
    logp, log1mp = coarse_loglik_terms(lam_grid, B, "exact")
    L = counts @ logp.T + (B - counts) @ log1mp.T
    idx = np.argmax(L, axis=1)
    d_idx, loga_idx = np.unravel_index(idx, (n_d_coarse, n_loga_coarse))
    d_coarse, loga_coarse = d_grid[d_idx], loga_grid[loga_idx]

    # temporarily override module-level fine-grid sizes used inside run_refine
    import spatial_shift_fixed_domain_validation as m
    old_nd, old_na, old_hw = m.N_D_FINE, m.N_LOGA_FINE, m.REFINE_HALFWIDTH_COARSE_STEPS
    m.N_D_FINE, m.N_LOGA_FINE, m.REFINE_HALFWIDTH_COARSE_STEPS = n_d_fine, n_loga_fine, refine_halfwidth_steps
    try:
        d_hat, _, _ = run_refine(counts, x, profile_fn, B, "exact", d_coarse, loga_coarse, d_step, loga_step)
    finally:
        m.N_D_FINE, m.N_LOGA_FINE, m.REFINE_HALFWIDTH_COARSE_STEPS = old_nd, old_na, old_hw
    return d_hat


def resolution_check(rng: np.random.Generator, n_trials: int) -> list[dict]:
    x = pixel_positions(N_PIXELS)
    profile_fn = PROFILES[PROFILE]
    out = []
    for B in RES_CHECK_B:
        for lam in RES_CHECK_LAMBDA:
            a_star = solve_gain_for_ppp(lam, D_STAR, profile_fn, x)
            lam_true = a_star * profile_fn(x - D_STAR)
            p_true = -np.expm1(-lam_true / B)
            counts = rng.binomial(B, p_true, size=(n_trials, N_PIXELS)).astype(np.float64)

            d_hat_base = fit_exact(counts, x, profile_fn, B,
                                    N_D_COARSE, N_LOGA_COARSE, N_D_FINE, N_LOGA_FINE,
                                    REFINE_HALFWIDTH_COARSE_STEPS)
            d_hat_2x = fit_exact(counts, x, profile_fn, B,
                                  2 * N_D_COARSE - 1, 2 * N_LOGA_COARSE - 1,
                                  2 * N_D_FINE - 1, 2 * N_LOGA_FINE - 1,
                                  REFINE_HALFWIDTH_COARSE_STEPS)

            base = summarize(d_hat_base, D_STAR)
            fine = summarize(d_hat_2x, D_STAR)
            var_pct_change = 100 * (fine["var"] - base["var"]) / base["var"]
            mse_pct_change = 100 * (fine["mse"] - base["mse"]) / base["mse"]
            rec = {
                "B": B, "lambda_bar": lam,
                "var_baseline": base["var"], "var_2x": fine["var"], "var_pct_change": var_pct_change,
                "mse_baseline": base["mse"], "mse_2x": fine["mse"], "mse_pct_change": mse_pct_change,
            }
            out.append(rec)
            print(f"B={B:2d} lambda={lam:5.2f}  Var: base={base['var']:.5g} 2x={fine['var']:.5g} "
                  f"({var_pct_change:+.3f}%)   MSE: base={base['mse']:.5g} 2x={fine['mse']:.5g} "
                  f"({mse_pct_change:+.3f}%)", flush=True)
    return out


def fit_poisson_mis(counts: np.ndarray, x: np.ndarray, profile_fn, B: int) -> np.ndarray:
    d_grid = np.linspace(D_DOMAIN[0], D_DOMAIN[1], N_D_COARSE)
    loga_grid = np.linspace(np.log(A_DOMAIN[0]), np.log(A_DOMAIN[1]), N_LOGA_COARSE)
    d_step = d_grid[1] - d_grid[0]
    loga_step = loga_grid[1] - loga_grid[0]
    lam_grid = lam_field(x, d_grid, loga_grid, profile_fn)
    loglam, const = coarse_loglik_terms(lam_grid, B, "poisson_mis")
    L = counts @ loglam.T + const[None, :]
    idx = np.argmax(L, axis=1)
    d_idx, loga_idx = np.unravel_index(idx, (N_D_COARSE, N_LOGA_COARSE))
    d_coarse, loga_coarse = d_grid[d_idx], loga_grid[loga_idx]
    d_hat, _, _ = run_refine(counts, x, profile_fn, B, "poisson_mis", d_coarse, loga_coarse, d_step, loga_step)
    return d_hat


def paired_bootstrap_ci(diff_or_ratio: np.ndarray, n_boot: int, seed: int) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    n = diff_or_ratio.shape[0]
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = diff_or_ratio[idx].mean(axis=1)
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    return float(lo), float(hi)


def paired_comparison_check(rng: np.random.Generator, n_trials: int) -> list[dict]:
    x = pixel_positions(N_PIXELS)
    profile_fn = PROFILES[PROFILE]
    out = []
    for B in RES_CHECK_B:
        for lam in RES_CHECK_LAMBDA:
            a_star = solve_gain_for_ppp(lam, D_STAR, profile_fn, x)
            lam_true = a_star * profile_fn(x - D_STAR)
            p_true = -np.expm1(-lam_true / B)
            counts = rng.binomial(B, p_true, size=(n_trials, N_PIXELS)).astype(np.float64)  # SAME data

            d_hat_exact = fit_exact(counts, x, profile_fn, B, N_D_COARSE, N_LOGA_COARSE,
                                     N_D_FINE, N_LOGA_FINE, REFINE_HALFWIDTH_COARSE_STEPS)
            d_hat_poisson = fit_poisson_mis(counts, x, profile_fn, B)

            sq_err_exact = (d_hat_exact - D_STAR) ** 2
            sq_err_poisson = (d_hat_poisson - D_STAR) ** 2

            mse_exact = float(sq_err_exact.mean())
            mse_poisson = float(sq_err_poisson.mean())
            diff = sq_err_poisson - sq_err_exact          # paired, per-trial
            ratio_trials = (sq_err_poisson + 1e-12) / (sq_err_exact + 1e-12)  # per-trial ratio (noisy but bootstrap-able)

            diff_ci = paired_bootstrap_ci(diff, N_BOOT, seed=100 + B)
            # Bootstrap the RATIO OF MEANS (not mean of per-trial ratios) -- resample trial indices,
            # recompute mean(sq_err_poisson)/mean(sq_err_exact) per resample.
            rng_b = np.random.default_rng(200 + B)
            idx = rng_b.integers(0, n_trials, size=(N_BOOT, n_trials))
            boot_ratio = sq_err_poisson[idx].mean(axis=1) / sq_err_exact[idx].mean(axis=1)
            ratio_ci = (float(np.percentile(boot_ratio, 2.5)), float(np.percentile(boot_ratio, 97.5)))

            rec = {
                "B": B, "lambda_bar": lam,
                "mse_exact": mse_exact, "mse_poisson": mse_poisson,
                "diff_mean": float(diff.mean()), "diff_ci95": list(diff_ci),
                "ratio_mean": mse_poisson / mse_exact, "ratio_ci95": list(ratio_ci),
            }
            out.append(rec)
            print(f"B={B:2d} lambda={lam:5.2f}  MSE_exact={mse_exact:.5g} MSE_poisson={mse_poisson:.5g}  "
                  f"diff={rec['diff_mean']:+.5g} CI{diff_ci}  ratio={rec['ratio_mean']:.4f} CI{ratio_ci}",
                  flush=True)
    return out


def main() -> None:
    out_dir = ROOT / "runs" / "spatial_shift_fixed_domain"
    rng = np.random.default_rng(SEED)

    print("=== Check 1: grid-resolution sensitivity (baseline vs 2x resolution, same data) ===")
    res_check = resolution_check(rng, N_TRIALS)

    print("\n=== Check 2: paired bootstrap CI, exact vs misspecified-Poisson (same data) ===")
    paired_check = paired_comparison_check(rng, N_TRIALS)

    out_path = out_dir / "checks.json"
    with open(out_path, "w") as f:
        json.dump({"resolution_check": res_check, "paired_comparison_check": paired_check,
                    "seed": SEED, "n_trials": N_TRIALS, "n_boot": N_BOOT}, f, indent=2)
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
