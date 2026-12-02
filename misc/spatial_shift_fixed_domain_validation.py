#!/usr/bin/env python3
"""Displacement validation with a FIXED, non-oracle search domain.

The previous script (spatial_shift_gain_joint_validation.py) centered the
(d, log a) search grid on the true parameter values with an adaptive
half-width derived from the theoretical CRB. That makes boundary-hit rates
and "did the estimator find the right answer" checks vacuous by
construction -- the grid was built to contain the answer.

This version fixes the search domain BEFORE looking at the true parameters,
identically across every condition and trial:

    D = [-1, 1]                (displacement, pixels; true d* in {0.10,0.25,0.40}
                                 sit comfortably inside)
    A = [1e-3, 1e3]             (gain, in natural units; a broad fixed range)

Estimator: profile likelihood, computed via a coarse-to-fine grid search
(not gradient-based, so "optimizer" = argmax over an explicit grid at each
stage):

    1. Coarse stage: a single shared (d, log a) grid spanning the full fixed
       domain (151 x 121 points), evaluated for all trials at once via the
       same likelihood-decomposes-into-a-matmul trick as before. This stage's
       boundary-hit rate is now a real diagnostic of estimator failure.
    2. Refine stage: for each trial independently, a small local grid
       (21 x 21 points) centered on THAT TRIAL's own coarse argmax (data-
       dependent, not oracle) spanning +/- 2 coarse grid steps, evaluated via
       a batched per-trial contraction (np.einsum).

Both the coarse mode and the refined estimate are reported for every
condition, per the requested checklist.

Second part: an estimator-comparison (not just CRB-comparison) at the
B-dependence conditions. The SAME simulated counts (same measurements) are
fit with two different likelihoods:

    - exact:        the true accumulated-Bernoulli/Binomial(B,p) likelihood
    - poisson_mis:  a MISSPECIFIED likelihood that treats the same observed
                    counts as Poisson(lambda) draws, ignoring the B-bin
                    binary quantization entirely (this is a genuinely wrong
                    model for how the data were generated, not merely an
                    approximation used for the theoretical bound)

comparing displacement MSE between the two fits at B in {4,7,14} and
lambda_bar in {3.25,7}, gauss_mix profile, d*=0.25 (same condition family as
the earlier B-check).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np

from spatial_shift_gain_joint_validation import (
    PROFILES, kappa, pixel_positions, solve_gain_for_ppp, fisher_theta,
)

SEED = 20260725
N_PIXELS = 16
LAMBDA_GRID_MAIN = [1.0, 3.25, 7.0, 11.0, 14.0]
D_STAR_GRID = [0.10, 0.25, 0.40]
B_MAIN = 7
N_TRIALS = 10_000

D_DOMAIN = (-1.0, 1.0)
A_DOMAIN = (1e-3, 1e3)
N_D_COARSE = 151
N_LOGA_COARSE = 121
N_D_FINE = 21
N_LOGA_FINE = 21
REFINE_HALFWIDTH_COARSE_STEPS = 2.0

N_BOOT = 2000
COARSE_BOUNDARY_HIT_MAX = 0.01
BIAS2_OVER_MSE_MAX = 0.10

# B-dependence x estimator-comparison
BCHECK_B_GRID = [4, 7, 14]
BCHECK_LAMBDA_GRID = [3.25, 7.0]
BCHECK_D_STAR = 0.25
BCHECK_PROFILE = "gauss_mix"


def pixel_x() -> np.ndarray:
    return pixel_positions(N_PIXELS)


def coarse_grids():
    d_grid = np.linspace(D_DOMAIN[0], D_DOMAIN[1], N_D_COARSE)
    loga_grid = np.linspace(np.log(A_DOMAIN[0]), np.log(A_DOMAIN[1]), N_LOGA_COARSE)
    return d_grid, loga_grid


def lam_field(x: np.ndarray, d_grid: np.ndarray, loga_grid: np.ndarray, profile_fn) -> np.ndarray:
    """(n_d, n_loga, N) grid of lambda_i(d,a)."""
    D, LA = np.meshgrid(d_grid, loga_grid, indexing="ij")
    A = np.exp(LA)
    return A[:, :, None] * profile_fn(x[None, None, :] - D[:, :, None])


def coarse_loglik_terms(lam_grid: np.ndarray, B: int, mode: str):
    """Return (feature_matrix, const_offset) such that
    L[trial, grid] = counts[trial] @ feature_matrix.T (+ B_term[trial] if exact) + const_offset[grid]."""
    n_d, n_loga, N = lam_grid.shape
    lam_flat = lam_grid.reshape(n_d * n_loga, N)
    if mode == "exact":
        p = -np.expm1(-lam_flat / B)
        logp = np.log(np.clip(p, 1e-300, 1.0))
        log1mp = np.log(np.clip(1.0 - p, 1e-300, 1.0))
        return logp, log1mp  # L = counts @ logp.T + (B-counts) @ log1mp.T
    elif mode == "poisson_mis":
        loglam = np.log(np.clip(lam_flat, 1e-300, None))
        const = -lam_flat.sum(axis=1)  # -sum_i lambda_i(d,a), per grid point
        return loglam, const  # L = counts @ loglam.T + const[None,:]
    raise ValueError(mode)


def run_coarse(counts: np.ndarray, x: np.ndarray, profile_fn, B: int, mode: str,
                d_grid: np.ndarray, loga_grid: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n_d, n_loga = d_grid.size, loga_grid.size
    lam_grid = lam_field(x, d_grid, loga_grid, profile_fn)
    term1, term2 = coarse_loglik_terms(lam_grid, B, mode)

    if mode == "exact":
        L = counts @ term1.T + (B - counts) @ term2.T
    else:
        L = counts @ term1.T + term2[None, :]

    idx = np.argmax(L, axis=1)
    d_idx, loga_idx = np.unravel_index(idx, (n_d, n_loga))
    boundary_hit = (d_idx == 0) | (d_idx == n_d - 1) | (loga_idx == 0) | (loga_idx == n_loga - 1)
    return d_grid[d_idx], loga_grid[loga_idx], boundary_hit


def run_refine(counts: np.ndarray, x: np.ndarray, profile_fn, B: int, mode: str,
               d_coarse_hat: np.ndarray, loga_coarse_hat: np.ndarray,
               d_coarse_step: float, loga_coarse_step: float) -> tuple[np.ndarray, np.ndarray]:
    n_trials = counts.shape[0]
    delta_d = np.linspace(-REFINE_HALFWIDTH_COARSE_STEPS * d_coarse_step,
                           REFINE_HALFWIDTH_COARSE_STEPS * d_coarse_step, N_D_FINE)
    delta_loga = np.linspace(-REFINE_HALFWIDTH_COARSE_STEPS * loga_coarse_step,
                              REFINE_HALFWIDTH_COARSE_STEPS * loga_coarse_step, N_LOGA_FINE)

    d_local = d_coarse_hat[:, None] + delta_d[None, :]            # (trials, n_d_fine)
    loga_local = loga_coarse_hat[:, None] + delta_loga[None, :]   # (trials, n_loga_fine)

    # lam[t, di, ai, p] = exp(loga_local[t,ai]) * f(x[p] - d_local[t,di])
    a_local = np.exp(loga_local)                                              # (trials, n_loga_fine)
    diff = d_local[:, :, None, None] - x[None, None, None, :]                 # (trials, n_d_fine, 1, N)
    f_val = profile_fn(-diff)                                                 # f(x-d): profile_fn(x-d)=profile_fn(-(d-x))
    lam = a_local[:, None, :, None] * f_val                                   # (trials, n_d_fine, n_loga_fine, N)

    if mode == "exact":
        p = -np.expm1(-lam / B)
        logp = np.log(np.clip(p, 1e-300, 1.0))
        log1mp = np.log(np.clip(1.0 - p, 1e-300, 1.0))
        L = np.einsum("tp,tdap->tda", counts, logp, optimize=True) + np.einsum("tp,tdap->tda", B - counts, log1mp, optimize=True)
    else:
        loglam = np.log(np.clip(lam, 1e-300, None))
        L = np.einsum("tp,tdap->tda", counts, loglam, optimize=True) - lam.sum(axis=3)

    flat_idx = L.reshape(n_trials, -1).argmax(axis=1)
    d_idx, a_idx = np.unravel_index(flat_idx, (N_D_FINE, N_LOGA_FINE))
    d_hat = d_local[np.arange(n_trials), d_idx]
    loga_hat = loga_local[np.arange(n_trials), a_idx]
    refine_boundary = (d_idx == 0) | (d_idx == N_D_FINE - 1) | (a_idx == 0) | (a_idx == N_LOGA_FINE - 1)
    return d_hat, loga_hat, refine_boundary


def bootstrap_var_ci(d_hat: np.ndarray, n_boot: int = N_BOOT, seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    n = d_hat.shape[0]
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_vars = d_hat[idx].var(axis=1, ddof=1)
    lo, hi = np.percentile(boot_vars, [2.5, 97.5])
    return float(lo), float(hi)


def summarize(d_hat: np.ndarray, d_star: float) -> dict:
    bias = float(np.mean(d_hat) - d_star)
    var = float(np.var(d_hat, ddof=1))
    mse = float(np.mean((d_hat - d_star) ** 2))
    return {"bias": bias, "var": var, "mse": mse,
            "bias2_over_mse": (bias**2 / mse) if mse > 0 else float("nan")}


def run_condition(profile_name: str, lambda_bar: float, d_star: float, B: int,
                   n_trials: int, rng: np.random.Generator, return_d_hat: bool = False) -> dict:
    x = pixel_x()
    profile_fn = PROFILES[profile_name]
    a_star = solve_gain_for_ppp(lambda_bar, d_star, profile_fn, x)
    assert A_DOMAIN[0] < a_star < A_DOMAIN[1], f"a*={a_star} outside fixed domain {A_DOMAIN}"

    lam_true = a_star * profile_fn(x - d_star)
    p_true = -np.expm1(-lam_true / B)
    counts = rng.binomial(B, p_true, size=(n_trials, N_PIXELS)).astype(np.float64)

    d_grid, loga_grid = coarse_grids()
    d_step = d_grid[1] - d_grid[0]
    loga_step = loga_grid[1] - loga_grid[0]

    d_coarse, loga_coarse, coarse_bnd = run_coarse(counts, x, profile_fn, B, "exact", d_grid, loga_grid)
    d_refined, loga_refined, refine_bnd = run_refine(counts, x, profile_fn, B, "exact",
                                                       d_coarse, loga_coarse, d_step, loga_step)

    coarse_stats = summarize(d_coarse, d_star)
    refined_stats = summarize(d_refined, d_star)

    J_exact = fisher_theta(x, d_star, a_star, B, profile_fn, poisson=False)
    J_poisson = fisher_theta(x, d_star, a_star, B, profile_fn, poisson=True)
    var_d_exact_theory = float(np.linalg.inv(J_exact)[0, 0])
    var_d_poisson_theory = float(np.linalg.inv(J_poisson)[0, 0])

    rec = {
        "profile": profile_name, "lambda_bar": lambda_bar, "d_star": d_star, "B": B,
        "a_star": a_star, "d_domain": D_DOMAIN, "a_domain": A_DOMAIN,
        "n_d_coarse": N_D_COARSE, "n_loga_coarse": N_LOGA_COARSE,
        "n_d_fine": N_D_FINE, "n_loga_fine": N_LOGA_FINE,
        "d_coarse_step": float(d_step), "loga_coarse_step": float(loga_step),
        "coarse_boundary_hit_frac": float(np.mean(coarse_bnd)),
        "refine_boundary_hit_frac": float(np.mean(refine_bnd)),
        "coarse": coarse_stats, "refined": refined_stats,
        "var_d_exact_theory": var_d_exact_theory, "var_d_poisson_theory": var_d_poisson_theory,
        "R_exact_refined": refined_stats["var"] / var_d_exact_theory,
        "R_poisson_refined": refined_stats["var"] / var_d_poisson_theory,
    }
    rec["valid"] = bool((rec["coarse_boundary_hit_frac"] < COARSE_BOUNDARY_HIT_MAX)
                         and (refined_stats["bias2_over_mse"] < BIAS2_OVER_MSE_MAX))
    if return_d_hat:
        rec["d_hat_refined"] = d_refined
    return rec


def run_estimator_comparison(lambda_bar: float, B: int, n_trials: int,
                              rng: np.random.Generator) -> dict:
    """Same simulated counts, fit with the exact vs. misspecified-Poisson likelihood."""
    x = pixel_x()
    profile_fn = PROFILES[BCHECK_PROFILE]
    d_star = BCHECK_D_STAR
    a_star = solve_gain_for_ppp(lambda_bar, d_star, profile_fn, x)

    lam_true = a_star * profile_fn(x - d_star)
    p_true = -np.expm1(-lam_true / B)
    counts = rng.binomial(B, p_true, size=(n_trials, N_PIXELS)).astype(np.float64)  # SAME data for both

    d_grid, loga_grid = coarse_grids()
    d_step = d_grid[1] - d_grid[0]
    loga_step = loga_grid[1] - loga_grid[0]

    results = {}
    for mode in ["exact", "poisson_mis"]:
        d_coarse, loga_coarse, coarse_bnd = run_coarse(counts, x, profile_fn, B, mode, d_grid, loga_grid)
        d_refined, loga_refined, refine_bnd = run_refine(counts, x, profile_fn, B, mode,
                                                           d_coarse, loga_coarse, d_step, loga_step)
        stats = summarize(d_refined, d_star)
        results[mode] = {
            **stats,
            "coarse_boundary_hit_frac": float(np.mean(coarse_bnd)),
            "refine_boundary_hit_frac": float(np.mean(refine_bnd)),
        }

    mse_ratio = results["poisson_mis"]["mse"] / results["exact"]["mse"]
    return {
        "lambda_bar": lambda_bar, "B": B, "d_star": d_star, "a_star": a_star,
        "profile": BCHECK_PROFILE, "results": results,
        "mse_ratio_poisson_over_exact": mse_ratio,
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out-dir", type=Path,
                    default=ROOT / "runs" / "spatial_shift_fixed_domain")
    p.add_argument("--n-trials", type=int, default=N_TRIALS)
    p.add_argument("--skip-main", action="store_true")
    p.add_argument("--skip-comparison", action="store_true")
    args = p.parse_args()

    rng = np.random.default_rng(SEED)
    records = []

    if not args.skip_main:
        print("=== Main grid, FIXED domain D=[-1,1], A=[1e-3,1e3], coarse->fine profile likelihood ===")
        for profile_name in PROFILES:
            for lam in LAMBDA_GRID_MAIN:
                for d_star in D_STAR_GRID:
                    rec = run_condition(profile_name, lam, d_star, B_MAIN, args.n_trials, rng,
                                         return_d_hat=True)
                    d_hat = rec.pop("d_hat_refined")
                    rec["var_ci95"] = list(bootstrap_var_ci(d_hat))
                    records.append(rec)
                    c, r = rec["coarse"], rec["refined"]
                    flag = "" if rec["valid"] else "  [INVALID: estimator failure]"
                    print(f"{profile_name:10s} lambda={lam:5.2f} d*={d_star:.2f}  "
                          f"COARSE: bias={c['bias']:+.4f} var={c['var']:.4g} mse={c['mse']:.4g}  "
                          f"REFINED: bias={r['bias']:+.4f} var={r['var']:.4g} mse={r['mse']:.4g}  "
                          f"R_exact={rec['R_exact_refined']:.3f} R_poisson={rec['R_poisson_refined']:.3f}  "
                          f"coarse_bnd={rec['coarse_boundary_hit_frac']:.4f} "
                          f"refine_bnd={rec['refine_boundary_hit_frac']:.4f}{flag}", flush=True)

    comparisons = []
    if not args.skip_comparison:
        print("\n=== Estimator comparison: exact vs. misspecified-Poisson likelihood, same data ===")
        for B in BCHECK_B_GRID:
            for lam in BCHECK_LAMBDA_GRID:
                comp = run_estimator_comparison(lam, B, args.n_trials, rng)
                comparisons.append(comp)
                ex, po = comp["results"]["exact"], comp["results"]["poisson_mis"]
                print(f"B={B:2d} lambda={lam:5.2f}  exact_MSE={ex['mse']:.4g} "
                      f"poisson_mis_MSE={po['mse']:.4g}  ratio(poisson/exact)={comp['mse_ratio_poisson_over_exact']:.3f}  "
                      f"exact_bias2/mse={ex['bias2_over_mse']:.4f} poisson_bias2/mse={po['bias2_over_mse']:.4f}",
                      flush=True)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_path = args.out_dir / "results.json"
    with open(out_path, "w") as f:
        json.dump({
            "records": records, "comparisons": comparisons,
            "seed": SEED, "n_trials": args.n_trials, "n_pixels": N_PIXELS,
            "d_domain": D_DOMAIN, "a_domain": A_DOMAIN,
            "n_d_coarse": N_D_COARSE, "n_loga_coarse": N_LOGA_COARSE,
            "n_d_fine": N_D_FINE, "n_loga_fine": N_LOGA_FINE,
            "refine_halfwidth_coarse_steps": REFINE_HALFWIDTH_COARSE_STEPS,
            "n_boot": N_BOOT,
        }, f, indent=2)
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
