#!/usr/bin/env python3
"""Geometric aperture-problem control: Fisher-matrix rank for edge vs. corner.

Small, purely analytic/deterministic companion to
finite_b_spatial_displacement_validation.py -- no Monte Carlo, no neural
network. It validates the "where displacement evidence survives" framing
directly: a single local edge constrains only the normal (cross-edge)
displacement component (rank-1 Fisher information), while a corner patch
with two distinct gradient orientations constrains both displacement
components (rank-2 / full-rank Fisher information).

For a 2D patch of pixels with known intensity field lambda(x,y) (no
displacement uncertainty here -- this is a statement about *available*
information, not an estimator), the 2x2 displacement Fisher-information
matrix is

    J_d = sum_i I_lambda(lambda_i) * grad(lambda_i) grad(lambda_i)^T

where I_lambda(lambda) = kappa(lambda,B) / lambda^2 is the same per-pixel
photon-counting Fisher information used throughout this analysis, and
grad(lambda_i) = (d lambda_i/dx, d lambda_i/dy) is the analytic gradient of
the noiseless intensity field.

Two patches:
  - "edge": lambda(x,y) = lambda_bar * exp(c*x)      (gradient purely in x)
  - "corner": top half of the patch is an x-edge, bottom half is a
    y-edge -- an L-shaped corner feature combining two orientations in one
    local window, the way a real image corner locally looks like two edges
    meeting rather than one smoothly rotating gradient.

Report the eigenvalues of J_d for each: the edge should give one large and
one ~0 eigenvalue (aperture problem: only normal motion is constrained), the
corner should give two comparable nonzero eigenvalues (both displacement
components constrained).
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np

B = 7
LAMBDA_BAR = 3.25   # paper's operating point
C = 0.25
PATCH_N = 16        # PATCH_N x PATCH_N pixel grid


def kappa(lam: np.ndarray, B: int) -> np.ndarray:
    return lam**2 / (B * np.expm1(lam / B))


def grid_coords(n: int) -> tuple[np.ndarray, np.ndarray]:
    v = np.arange(n) - (n - 1) / 2.0
    X, Y = np.meshgrid(v, v, indexing="xy")
    return X, Y


def edge_patch(lambda_bar: float, c: float, n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Single vertical edge: gradient purely along x."""
    X, Y = grid_coords(n)
    lam = lambda_bar * np.exp(c * X)
    dlam_dx = c * lam
    dlam_dy = np.zeros_like(lam)
    return lam, dlam_dx, dlam_dy


def corner_patch(lambda_bar: float, c: float, n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """L-shaped corner: top half is an x-edge, bottom half is a y-edge."""
    X, Y = grid_coords(n)
    top = Y >= 0
    lam = np.where(top, lambda_bar * np.exp(c * X), lambda_bar * np.exp(c * Y))
    dlam_dx = np.where(top, c * lam, 0.0)
    dlam_dy = np.where(top, 0.0, c * lam)
    return lam, dlam_dx, dlam_dy


def fisher_matrix(lam: np.ndarray, dlam_dx: np.ndarray, dlam_dy: np.ndarray, B: int) -> np.ndarray:
    i_lambda = kappa(lam, B) / lam**2   # = 1 / (B*(exp(lam/B)-1))
    Jxx = np.sum(i_lambda * dlam_dx * dlam_dx)
    Jxy = np.sum(i_lambda * dlam_dx * dlam_dy)
    Jyy = np.sum(i_lambda * dlam_dy * dlam_dy)
    return np.array([[Jxx, Jxy], [Jxy, Jyy]])


def report(name: str, lam: np.ndarray, dlam_dx: np.ndarray, dlam_dy: np.ndarray, B: int) -> dict:
    J = fisher_matrix(lam, dlam_dx, dlam_dy, B)
    eigvals, eigvecs = np.linalg.eigh(J)
    condition = float(eigvals[-1] / max(eigvals[0], 1e-300))
    rank_ratio = float(eigvals[0] / eigvals[-1])
    print(f"\n=== {name} patch (B={B}, lambda_bar={LAMBDA_BAR}, c={C}, {PATCH_N}x{PATCH_N} pixels) ===")
    print(f"J_d =\n{J}")
    print(f"eigenvalues = {eigvals}  (smaller, larger)")
    print(f"smaller/larger eigenvalue ratio = {rank_ratio:.6f}  "
          f"({'rank-1 / aperture problem' if rank_ratio < 0.01 else 'full rank'})")
    return {
        "name": name, "J_d": J.tolist(), "eigenvalues": eigvals.tolist(),
        "eigenvectors": eigvecs.tolist(), "rank_ratio": rank_ratio,
    }


def main() -> None:
    out_dir = ROOT / "runs" / "finite_b_aperture_geometry"
    out_dir.mkdir(parents=True, exist_ok=True)

    results = []
    lam, dx, dy = edge_patch(LAMBDA_BAR, C, PATCH_N)
    results.append(report("edge", lam, dx, dy, B))

    lam, dx, dy = corner_patch(LAMBDA_BAR, C, PATCH_N)
    results.append(report("corner", lam, dx, dy, B))

    with open(out_dir / "results.json", "w") as f:
        json.dump({"results": results, "B": B, "lambda_bar": LAMBDA_BAR, "c": C, "patch_n": PATCH_N}, f, indent=2)
    print(f"\nSaved: {out_dir / 'results.json'}")


if __name__ == "__main__":
    main()
