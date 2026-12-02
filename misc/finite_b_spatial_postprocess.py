#!/usr/bin/env python3
"""Post-processing of the spatial-patch displacement-validation run.

No new heavy simulation: this re-runs the *same* 12 (lambda_bar, c) conditions
at B=7 with the same seed and same 20,000 trials as
finite_b_spatial_displacement_validation.py (bit-identical results), the only
difference being that raw per-trial d_hat samples are retained so a bootstrap
CI can be computed -- the original run only saved summary statistics.
Everything else here (patch-level Fisher sums, patch-level information
optimum, ratio tables, c^2-collapse check) is closed-form post-processing of
already-computed quantities, not new sampling.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np

from finite_b_spatial_displacement_validation import (
    B_MAIN, C_VALUES, LAMBDA_GRID_MAIN, N_PIXELS, D_STAR, N_TRIALS, SEED,
    kappa, pixel_positions, run_condition,
)

OUT_DIR = ROOT / "runs" / "finite_b_spatial_displacement"
N_BOOT = 2000
MAIN_TABLE_LAMBDAS = [3.25, 7.0, 11.0, 14.0]
PATCH_OPT_GRID = np.arange(0.1, 18.0 + 1e-9, 0.01)


def bootstrap_var_ci(d_hat: np.ndarray, n_boot: int = N_BOOT, seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    n = d_hat.shape[0]
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_vars = d_hat[idx].var(axis=1, ddof=1)
    lo, hi = np.percentile(boot_vars, [2.5, 97.5])
    return float(lo), float(hi)


def patch_level_optimum(lambda_bar_grid: np.ndarray, c: float, B: int,
                         n_pixels: int = N_PIXELS, d_star: float = D_STAR) -> tuple[float, float, np.ndarray]:
    """J_exact(lambda_bar) summed over actual per-pixel lambda_i, found on a
    dense lambda_bar grid -- not the single-measurement 1.5936*B result."""
    x = pixel_positions(n_pixels)
    J = np.empty_like(lambda_bar_grid)
    for k, lb in enumerate(lambda_bar_grid):
        lam_i = lb * np.exp(c * (x - d_star))
        J[k] = np.sum(c**2 * kappa(lam_i, B))
    k_star = int(np.argmax(J))
    return float(lambda_bar_grid[k_star]), float(J[k_star]), J


def main() -> None:
    rng = np.random.default_rng(SEED)  # identical seed/order -> identical draws to the original run
    records = []
    for c in C_VALUES:
        for lam in LAMBDA_GRID_MAIN:
            rec = run_condition(lam, c, B_MAIN, N_TRIALS, rng, return_d_hat=True)
            d_hat = rec.pop("d_hat")
            ci_lo, ci_hi = bootstrap_var_ci(d_hat)
            rec["var_ci95"] = [ci_lo, ci_hi]
            records.append(rec)

    # ---- item 3: patch-level information optimum (per c) ----
    patch_optima = {}
    for c in C_VALUES:
        lam_star, J_star, J_curve = patch_level_optimum(PATCH_OPT_GRID, c, B_MAIN)
        patch_optima[str(c)] = {"lambda_bar_star_patch": lam_star, "J_exact_at_star": J_star}
        print(f"c={c}: patch-level optimum lambda_bar*_patch = {lam_star:.2f} "
              f"(single-measurement 1.5936*B = {1.5936*B_MAIN:.2f}, for reference only)")

    # ---- items 1,2,4: per-condition table ----
    print(f"\n{'c':>5} {'lambda':>7} {'Var':>10} {'Bias^2':>10} {'MSE':>10} {'r_bias':>8} "
          f"{'boundary':>9} {'V_exact':>10} {'V_poisson':>10} {'R_exact':>8} {'R_poisson':>9} "
          f"{'Var_CI_lo':>10} {'Var_CI_hi':>10}")
    for r in records:
        bias2 = r["empirical_bias"] ** 2
        r_bias = r["bias2_over_mse"]
        R_exact = r["empirical_var"] / r["var_exact_theory"]
        R_poisson = r["empirical_var"] / r["var_poisson_theory"]
        print(f"{r['c']:>5.2f} {r['lambda_bar']:>7.2f} {r['empirical_var']:>10.5g} {bias2:>10.5g} "
              f"{r['empirical_mse']:>10.5g} {r_bias:>8.4f} {r['boundary_hit_frac']:>9.4f} "
              f"{r['var_exact_theory']:>10.5g} {r['var_poisson_theory']:>10.5g} "
              f"{R_exact:>8.3f} {R_poisson:>9.3f} {r['var_ci95'][0]:>10.5g} {r['var_ci95'][1]:>10.5g}")

    # ---- item 4: main 4-row table (representative fluxes) ----
    print("\nMain table (representative fluxes):")
    print(f"{'c':>5} {'lambda':>7} {'R_exact':>9} {'R_poisson':>10} {'Bias2/MSE (r_bias)':>20}")
    main_rows = []
    for c in C_VALUES:
        for r in records:
            if r["c"] == c and r["lambda_bar"] in MAIN_TABLE_LAMBDAS:
                R_exact = r["empirical_var"] / r["var_exact_theory"]
                R_poisson = r["empirical_var"] / r["var_poisson_theory"]
                main_rows.append({**r, "R_exact": R_exact, "R_poisson": R_poisson})
                print(f"{c:>5.2f} {r['lambda_bar']:>7.2f} {R_exact:>9.3f} {R_poisson:>10.3f} "
                      f"{r['bias2_over_mse']:>20.4f}")

    # ---- item 6: c^2 * Var(d_hat) collapse check ----
    print("\nContrast-normalization check: c^2 * Var(d_hat)")
    by_lambda: dict[float, dict[float, float]] = {}
    for r in records:
        by_lambda.setdefault(r["lambda_bar"], {})[r["c"]] = r["c"] ** 2 * r["empirical_var"]
    max_reldiff = 0.0
    collapse_rows = []
    for lam in LAMBDA_GRID_MAIN:
        vals = by_lambda[lam]
        c1, c2 = C_VALUES
        v1, v2 = vals[c1], vals[c2]
        reldiff = abs(v1 - v2) / (0.5 * (v1 + v2))
        max_reldiff = max(max_reldiff, reldiff)
        collapse_rows.append({"lambda_bar": lam, f"c2Var_c{c1}": v1, f"c2Var_c{c2}": v2, "reldiff": reldiff})
        print(f"lambda={lam:6.2f}  c^2*Var(c={c1})={v1:.5g}  c^2*Var(c={c2})={v2:.5g}  reldiff={reldiff:.4f}")
    print(f"max relative difference across flux levels = {max_reldiff:.4f} "
          f"({'collapse holds -- merge into one graph' if max_reldiff < 0.15 else 'notable residual c-dependence'})")

    out = {
        "records": records, "patch_optima": patch_optima, "n_boot": N_BOOT,
        "main_table": main_rows, "collapse_check": collapse_rows, "max_reldiff": max_reldiff,
    }
    out_path = OUT_DIR / "postprocess.json"
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
