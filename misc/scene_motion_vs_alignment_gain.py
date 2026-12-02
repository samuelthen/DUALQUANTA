#!/usr/bin/env python3
"""Scene-level: does observable motion predict where alignment helps?

For each of the 31 i2-2kfps test scenes, compares the H/8 alignment gain
    delta_PSNR_s = PSNR_h8,s - PSNR_no-align,s
(from existing eval CSVs -- no retraining, no new inference beyond the one
no_align.pth eval already run) against a scene-level summary of observable
motion built from the same clean-flow / intensity maps used throughout this
analysis (RAFT-large frame-1-to-frame-6 flow, native resolution, ppp=3.25,
bins=7 -- identical convention to compute_finite_b_controls.py and the
appendix E D_align pipeline).

Two predefined statistics (not selected after the fact):
    q_s = mean_x[ c(x)^2 d_n(x)^2 lambda(x) ]
    f_s = fraction of pixels with c(x)^2 d_n(x)^2 lambda(x) > tau
where tau is the 90th percentile of the pooled (all 31 scenes) distribution
of c^2 d_n^2 lambda -- a single fixed global threshold, not tuned per scene.

f_s is the primary measure (more robust to outlier pixels than the mean);
q_s is reported as a secondary check. Spearman correlation with delta_PSNR_s
is computed for both, with a 31-scene bootstrap 95% CI.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from scipy.stats import spearmanr
from torchvision.models.optical_flow import Raft_Large_Weights, raft_large


from src.analysis.offset_energy import (
    HALF_WIN, compute_dalign_components, list_first_window_scenes, load_rgb_sequence,
)

TEST_ROOT = Path("/data/spad/i2-2kfps_v1/i2-2kfps_v1_png/test")
H8_CSV = ROOT / "runs" / "finite_b_spatial_displacement" / "dcn_h8_eval_results.csv"
NOALIGN_CSV = ROOT / "runs" / "finite_b_spatial_displacement" / "no_align_eval_results.csv"
OUT_DIR = ROOT / "runs" / "scene_motion_vs_alignment_gain"
PERCENTILE = 90.0
N_BOOT = 20000
SEED = 20260723


def load_psnr_csv(path: Path) -> dict[str, float]:
    out = {}
    with open(path) as f:
        r = csv.DictReader(f)
        for row in r:
            if row["scene"] == "MEAN":
                continue
            out[row["scene"]] = float(row["psnr_gam"])
    return out


def bootstrap_spearman_ci(x: np.ndarray, y: np.ndarray, n_boot: int = N_BOOT, seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    n = x.shape[0]
    idx = rng.integers(0, n, size=(n_boot, n))
    rhos = np.array([spearmanr(x[i], y[i])[0] for i in idx])
    lo, hi = np.percentile(rhos, [2.5, 97.5])
    return float(lo), float(hi)


def main() -> None:
    psnr_h8 = load_psnr_csv(H8_CSV)
    psnr_noalign = load_psnr_csv(NOALIGN_CSV)
    common_scenes = sorted(set(psnr_h8) & set(psnr_noalign))
    print(f"{len(common_scenes)} scenes with both PSNR values")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    weights = Raft_Large_Weights.DEFAULT
    raft_transforms = weights.transforms()
    raft_model = raft_large(weights=weights).to(device).eval()

    scenes = list_first_window_scenes(TEST_ROOT, 31)
    scenes = [s for s in scenes if s.name in common_scenes]

    per_scene_maps = {}
    for i, scene_dir in enumerate(scenes):
        seq_rgb, frame_paths = load_rgb_sequence(scene_dir)
        comp = compute_dalign_components(
            raft_model, raft_transforms, seq_rgb, frame_paths,
            0, HALF_WIN, device,
        )
        m = (comp["contrast"] ** 2) * (comp["d_n"] ** 2) * comp["lambda"]
        per_scene_maps[scene_dir.name] = m
        print(f"[{i+1:02d}/{len(scenes)}] {scene_dir.name} done", flush=True)

    del raft_model

    pooled = np.concatenate([m.reshape(-1) for m in per_scene_maps.values()])
    tau = float(np.percentile(pooled, PERCENTILE))
    print(f"\nGlobal threshold tau ({PERCENTILE}th percentile of pooled c^2 d_n^2 lambda) = {tau:.6g}")

    scene_names = sorted(per_scene_maps.keys())
    q = np.array([per_scene_maps[s].mean() for s in scene_names])
    f = np.array([np.mean(per_scene_maps[s] > tau) for s in scene_names])
    delta_psnr = np.array([psnr_h8[s] - psnr_noalign[s] for s in scene_names])

    rho_f, p_f = spearmanr(f, delta_psnr)
    rho_q, p_q = spearmanr(q, delta_psnr)
    ci_f = bootstrap_spearman_ci(f, delta_psnr, seed=1)
    ci_q = bootstrap_spearman_ci(q, delta_psnr, seed=2)

    print(f"\nPRIMARY  f_s (frac. pixels > tau) vs delta_PSNR: "
          f"Spearman rho={rho_f:.4f} (p={p_f:.4g}), 95% CI {ci_f}")
    print(f"SECONDARY q_s (mean c^2 d_n^2 lambda) vs delta_PSNR: "
          f"Spearman rho={rho_q:.4f} (p={p_q:.4g}), 95% CI {ci_q}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = {
        "scene_names": scene_names,
        "q_s": q.tolist(), "f_s": f.tolist(), "delta_psnr": delta_psnr.tolist(),
        "tau": tau, "percentile": PERCENTILE,
        "psnr_h8": [psnr_h8[s] for s in scene_names],
        "psnr_noalign": [psnr_noalign[s] for s in scene_names],
        "spearman_f": {"rho": float(rho_f), "p": float(p_f), "ci95": list(ci_f)},
        "spearman_q": {"rho": float(rho_q), "p": float(p_q), "ci95": list(ci_q)},
    }
    with open(OUT_DIR / "results.json", "w") as fh:
        json.dump(out, fh, indent=2)
    print(f"\nSaved: {OUT_DIR / 'results.json'}")


if __name__ == "__main__":
    main()
