#!/usr/bin/env python3
"""Displacement validation with a non-confounded spatial profile + joint
(d, log a) nuisance-aware estimation.

Why the previous script (finite_b_spatial_displacement_validation.py) is
insufficient: its profile lambda_i(d) = lambda_bar * exp(c*(x_i - d)) factors
as [lambda_bar * exp(-c*d)] * exp(c*x_i) -- a single global scale times a
d-independent shape. Translating d is therefore mathematically identical to
rescaling the whole patch's brightness; the "displacement" estimator was
provably equivalent to a scalar amplitude estimator composed with a known
monotonic map d <-> a. Bootstrap CIs, bias checks and trial count cannot fix
a construct-validity problem in the signal model itself.

Fix: use a profile whose *shape* (not just amplitude) changes under
translation, and jointly estimate the true unknown (displacement, log-gain)
pair by maximizing the exact 2D accumulated-Bernoulli likelihood, so an
exposure mismatch cannot masquerade as displacement.

    lambda_i(d, a) = a * f(x_i - d)

Profiles used (neither is invariant to translation under a global rescale --
verified numerically via the Fisher-matrix condition number, see
`diagnostics.fisher_condition_number` in the saved JSON):

  - "gauss_mix": asymmetric two-bump mixture
        f(u) = eps + 0.7*exp(-(u-mu1)^2/(2*s1^2)) + 0.4*exp(-(u-mu2)^2/(2*s2^2))
        mu1=-0.35, mu2=+0.45, s1=1.0, s2=1.3, eps=0.02
    (asymmetric weights/centers/widths specifically to break any residual
    reflection symmetry)

  - "logistic": smoothed single-edge transition
        f(u) = eps + 1.0 / (1 + exp(-u/w)),  w=1.2, eps=0.02

The nuisance-aware Fisher matrix (theta = (d, log a)):

    J_theta = sum_i I_lambda(lambda_i) * (d lambda_i/d theta)(d lambda_i/d theta)^T
    d lambda_i/d d      = -a * f'(x_i - d)
    d lambda_i/d log(a) =  a * f(x_i - d) = lambda_i

    exact:   I_lambda(lambda) = 1 / (B*(exp(lambda/B)-1))  = kappa(lambda,B)/lambda^2
    Poisson: I_lambda(lambda) = 1 / lambda

    Var(d_hat) >= [J_theta^-1]_dd     (marginalized over the log(a) nuisance)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np

SEED = 20260724
N_PIXELS = 16
LAMBDA_GRID_MAIN = [1.0, 3.25, 7.0, 11.0, 14.0]
D_STAR_GRID = [0.10, 0.25, 0.40]
B_MAIN = 7
B_CHECK_GRID = [4, 7, 14]
B_CHECK_LAMBDA = 3.25
B_CHECK_D_STAR = 0.25
N_TRIALS = 10_000
N_D_GRID = 251
N_LOGA_GRID = 101
GRID_SIGMA_COVERAGE = 8.0
D_HALFWIDTH_CAP = 5.0
LOGA_HALFWIDTH_CAP = 5.0
N_BOOT = 2000
FD_H = 1e-4  # finite-difference step for f'(x)

BIAS2_OVER_MSE_MAX = 0.10
BOUNDARY_HIT_MAX = 0.01


def kappa(lam: np.ndarray, B: int) -> np.ndarray:
    return lam**2 / (B * np.expm1(lam / B))


def gauss_mix(u: np.ndarray, eps=0.02, w1=0.7, w2=0.4,
              mu1=-0.35, mu2=0.45, s1=1.0, s2=1.3) -> np.ndarray:
    return (eps + w1 * np.exp(-(u - mu1) ** 2 / (2 * s1 ** 2))
                 + w2 * np.exp(-(u - mu2) ** 2 / (2 * s2 ** 2)))


def logistic(u: np.ndarray, eps=0.02, amp=1.0, width=1.2) -> np.ndarray:
    return eps + amp / (1.0 + np.exp(-u / width))


PROFILES = {"gauss_mix": gauss_mix, "logistic": logistic}


def profile_deriv(profile_fn, u: np.ndarray, h: float = FD_H) -> np.ndarray:
    return (profile_fn(u + h) - profile_fn(u - h)) / (2 * h)


def pixel_positions(n: int) -> np.ndarray:
    return np.arange(n) - (n - 1) / 2.0


def solve_gain_for_ppp(lambda_bar: float, d: float, profile_fn, x: np.ndarray) -> float:
    """a such that mean_i[a*f(x_i-d)] == lambda_bar exactly."""
    f_vals = profile_fn(x - d)
    return float(lambda_bar * x.size / np.sum(f_vals))


def fisher_theta(x: np.ndarray, d: float, a: float, B: int, profile_fn,
                  poisson: bool = False) -> np.ndarray:
    u = x - d
    f = profile_fn(u)
    fprime = profile_deriv(profile_fn, u)
    lam = a * f
    dlam_dd = -a * fprime
    dlam_dloga = lam
    i_lambda = (1.0 / lam) if poisson else (kappa(lam, B) / lam**2)
    Jdd = float(np.sum(i_lambda * dlam_dd * dlam_dd))
    Jda = float(np.sum(i_lambda * dlam_dd * dlam_dloga))
    Jaa = float(np.sum(i_lambda * dlam_dloga * dlam_dloga))
    return np.array([[Jdd, Jda], [Jda, Jaa]])


def run_condition(profile_name: str, lambda_bar: float, d_star: float, B: int,
                   n_trials: int, rng: np.random.Generator,
                   n_pixels: int = N_PIXELS, return_d_hat: bool = False) -> dict:
    x = pixel_positions(n_pixels)
    profile_fn = PROFILES[profile_name]
    a_star = solve_gain_for_ppp(lambda_bar, d_star, profile_fn, x)
    log_a_star = float(np.log(a_star))

    J_exact = fisher_theta(x, d_star, a_star, B, profile_fn, poisson=False)
    J_poisson = fisher_theta(x, d_star, a_star, B, profile_fn, poisson=True)
    cond_exact = float(np.linalg.cond(J_exact))
    Jinv_exact = np.linalg.inv(J_exact)
    Jinv_poisson = np.linalg.inv(J_poisson)
    var_d_exact_theory = float(Jinv_exact[0, 0])
    var_d_poisson_theory = float(Jinv_poisson[0, 0])
    var_loga_exact_theory = float(Jinv_exact[1, 1])
    var_loga_poisson_theory = float(Jinv_poisson[1, 1])

    sigma_d = np.sqrt(max(var_d_exact_theory, var_d_poisson_theory, 1e-10))
    sigma_loga = np.sqrt(max(var_loga_exact_theory, var_loga_poisson_theory, 1e-10))
    halfwidth_d = min(D_HALFWIDTH_CAP, max(0.05, GRID_SIGMA_COVERAGE * sigma_d))
    halfwidth_loga = min(LOGA_HALFWIDTH_CAP, max(0.05, GRID_SIGMA_COVERAGE * sigma_loga))

    d_grid = np.linspace(d_star - halfwidth_d, d_star + halfwidth_d, N_D_GRID)
    loga_grid = np.linspace(log_a_star - halfwidth_loga, log_a_star + halfwidth_loga, N_LOGA_GRID)

    lam_true = a_star * profile_fn(x - d_star)
    p_true = -np.expm1(-lam_true / B)
    counts = rng.binomial(B, p_true, size=(n_trials, n_pixels))

    D, LA = np.meshgrid(d_grid, loga_grid, indexing="ij")           # (n_d, n_loga)
    A = np.exp(LA)
    lam_grid = A[:, :, None] * profile_fn(x[None, None, :] - D[:, :, None])  # (n_d,n_loga,N)
    p_grid = -np.expm1(-lam_grid / B)
    logp = np.log(np.clip(p_grid, 1e-300, 1.0)).reshape(N_D_GRID * N_LOGA_GRID, n_pixels)
    log1mp = np.log(np.clip(1.0 - p_grid, 1e-300, 1.0)).reshape(N_D_GRID * N_LOGA_GRID, n_pixels)

    L = counts @ logp.T + (B - counts) @ log1mp.T                    # (n_trials, n_d*n_loga)
    idx = np.argmax(L, axis=1)
    d_idx, loga_idx = np.unravel_index(idx, (N_D_GRID, N_LOGA_GRID))
    d_hat = d_grid[d_idx]

    bias = float(np.mean(d_hat) - d_star)
    var = float(np.var(d_hat, ddof=1))
    mse = float(np.mean((d_hat - d_star) ** 2))
    boundary_hit = float(np.mean((d_idx == 0) | (d_idx == N_D_GRID - 1)
                                  | (loga_idx == 0) | (loga_idx == N_LOGA_GRID - 1)))
    bias2_over_mse = (bias**2 / mse) if mse > 0 else float("nan")
    valid = (bias2_over_mse < BIAS2_OVER_MSE_MAX) and (boundary_hit < BOUNDARY_HIT_MAX)

    rec = {
        "profile": profile_name, "lambda_bar": lambda_bar, "d_star": d_star, "B": B,
        "n_pixels": n_pixels, "a_star": a_star, "log_a_star": log_a_star,
        "fisher_condition_number_exact": cond_exact,
        "empirical_bias": bias, "empirical_var": var, "empirical_mse": mse,
        "bias2_over_mse": bias2_over_mse, "boundary_hit_frac": boundary_hit,
        "var_d_exact_theory": var_d_exact_theory, "var_d_poisson_theory": var_d_poisson_theory,
        "R_exact": var / var_d_exact_theory, "R_poisson": var / var_d_poisson_theory,
        "d_grid_halfwidth": halfwidth_d, "loga_grid_halfwidth": halfwidth_loga,
        "n_d_grid": N_D_GRID, "n_loga_grid": N_LOGA_GRID,
        "valid": bool(valid),
    }
    if return_d_hat:
        rec["d_hat"] = d_hat
    return rec


def bootstrap_var_ci(d_hat: np.ndarray, n_boot: int = N_BOOT, seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    n = d_hat.shape[0]
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_vars = d_hat[idx].var(axis=1, ddof=1)
    lo, hi = np.percentile(boot_vars, [2.5, 97.5])
    return float(lo), float(hi)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out-dir", type=Path,
                    default=ROOT / "runs" / "spatial_shift_gain_joint")
    p.add_argument("--n-trials", type=int, default=N_TRIALS)
    p.add_argument("--skip-main", action="store_true")
    p.add_argument("--skip-bcheck", action="store_true")
    args = p.parse_args()

    rng = np.random.default_rng(SEED)
    records = []

    if not args.skip_main:
        print("=== Main grid: 2 profiles x 5 lambda_bar x 3 d_star, B=7 ===")
        for profile_name in PROFILES:
            for lam in LAMBDA_GRID_MAIN:
                for d_star in D_STAR_GRID:
                    rec = run_condition(profile_name, lam, d_star, B_MAIN, args.n_trials, rng,
                                         return_d_hat=True)
                    d_hat = rec.pop("d_hat")
                    rec["var_ci95"] = list(bootstrap_var_ci(d_hat))
                    records.append(rec)
                    flag = "" if rec["valid"] else "  [INVALID]"
                    print(f"{profile_name:10s} lambda={lam:5.2f} d*={d_star:.2f} B={B_MAIN}  "
                          f"cond#={rec['fisher_condition_number_exact']:.3g}  "
                          f"Var={rec['empirical_var']:.4g} Bias2={rec['empirical_bias']**2:.4g} "
                          f"MSE={rec['empirical_mse']:.4g}  R_exact={rec['R_exact']:.3f} "
                          f"R_poisson={rec['R_poisson']:.3f}  bias2/mse={rec['bias2_over_mse']:.4f} "
                          f"boundary={rec['boundary_hit_frac']:.4f}{flag}", flush=True)

    bcheck_records = []
    if not args.skip_bcheck:
        print("\n=== B-dependence check: gauss_mix, lambda=3.25, d*=0.25, B in {4,7,14} ===")
        for B in B_CHECK_GRID:
            rec = run_condition("gauss_mix", B_CHECK_LAMBDA, B_CHECK_D_STAR, B, args.n_trials, rng,
                                 return_d_hat=True)
            d_hat = rec.pop("d_hat")
            rec["var_ci95"] = list(bootstrap_var_ci(d_hat))
            bcheck_records.append(rec)
            print(f"B={B:2d}  Var={rec['empirical_var']:.4g}  V_exact={rec['var_d_exact_theory']:.4g}  "
                  f"V_poisson={rec['var_d_poisson_theory']:.4g}  R_exact={rec['R_exact']:.3f} "
                  f"R_poisson={rec['R_poisson']:.3f}  bias2/mse={rec['bias2_over_mse']:.4f} "
                  f"boundary={rec['boundary_hit_frac']:.4f}", flush=True)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_path = args.out_dir / "results.json"
    with open(out_path, "w") as f:
        json.dump({
            "records": records, "bcheck_records": bcheck_records,
            "seed": SEED, "n_trials": args.n_trials, "n_pixels": N_PIXELS,
            "n_boot": N_BOOT, "n_d_grid": N_D_GRID, "n_loga_grid": N_LOGA_GRID,
            "grid_sigma_coverage": GRID_SIGMA_COVERAGE,
            "d_halfwidth_cap": D_HALFWIDTH_CAP, "loga_halfwidth_cap": LOGA_HALFWIDTH_CAP,
            "bias2_over_mse_max": BIAS2_OVER_MSE_MAX, "boundary_hit_max": BOUNDARY_HIT_MAX,
            "fd_h": FD_H,
        }, f, indent=2)
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
