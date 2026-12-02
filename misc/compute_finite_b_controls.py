#!/usr/bin/env python3
"""Finite-B factor controls for the D_align edge-map-control analysis (appendix E).

Extends the H/8 edge-map-control comparison (gradient energy / c^2 / full D_align /
shuffled D_align) with a ladder that isolates the incremental effect of each factor
in D_align = c^2 * d_n^2 * kappa(lambda, B):

    M1 = d_n^2
    M2 = c^2 * d_n^2
    M3 = c^2 * d_n^2 * lambda            (naive Poisson / mean-variance weighting)
    M4 = c^2 * d_n^2 * kappa(lambda, B)  (exact finite-B weighting; == full D_align)

Methodology matches the appendix E edge-map-control table exactly: same 31
i2-2kfps test scenes, same frame-1-to-frame-6 pair (RAFT-large, clean input),
same H/8 DCN checkpoint, same 64x128 native alignment grid via 2x2 mean
pooling. Deciles are formed *within each scene* (not globally), top-decile
enrichment and Spearman rank correlation are computed per scene, and the
reported statistics are the mean over the 31 scenes with a 20,000-resample
scene-level bootstrap 95% CI.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from typing import Dict, List

import numpy as np
import torch
from scipy.stats import spearmanr
from torchvision.models.optical_flow import Raft_Large_Weights, raft_large

os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".matplotlib-cache"))

from src.analysis.offset_energy import (
    HALF_WIN,
    compute_dalign_components,
    dcn_offset_energy,
    downsample_mean_2d,
    list_first_window_scenes,
    load_rgb_sequence,
    make_decile_edges,
    make_spad_sequence,
)
from src.models.net import SPADNet
from src.utils import load_checkpoint, load_config

WORKSPACE_ROOT = ROOT.parent
MAP_NAMES = ["d_n^2", "c^2 d_n^2", "c^2 d_n^2 lambda", "c^2 d_n^2 kappa(lambda,B)"]
N_BOOT = 20000


def parse_args() -> argparse.Namespace:
    out_dir = ROOT / "runs" / "finite_b_controls"
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--test-root", type=Path,
                    default=Path("/data/spad/i2-2kfps_v1/i2-2kfps_v1_png/test"))
    p.add_argument("--max-scenes", type=int, default=31)
    p.add_argument("--neighbor-index", type=int, default=0)
    p.add_argument("--center-index", type=int, default=HALF_WIN)
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--ckpt-dir", type=Path, default=ROOT / "checkpoints" / "table1_mono")
    p.add_argument("--stem", default="dcn_h8")
    p.add_argument("--out-json", type=Path, default=out_dir / "finite_b_controls.json")
    return p.parse_args()


def build_model(stem: str, ckpt_dir: Path, device: torch.device) -> SPADNet:
    cfg = load_config(str(ROOT / "configs" / "mono" / f"{stem}.yaml"))["model"]
    model = SPADNet(
        T=cfg.get("T", 11),
        bc=cfg.get("base_channels", 32),
        nb=cfg.get("n_blocks", 2),
        nfpm=cfg.get("n_fpm", 2),
        mode=cfg["mode"],
        raft_ckpt=cfg.get("raft_ckpt", ""),
    ).to(device)
    ckpt = load_checkpoint(str(ckpt_dir / f"{stem}.pth"), device)
    model.load_state_dict(ckpt["model"], strict=True)
    model.eval()
    return model


def per_scene_stats(map_vals: np.ndarray, energy_vals: np.ndarray) -> tuple[float, float]:
    """Within-scene decile top-bin enrichment + Spearman rho for one map."""
    edges = make_decile_edges(map_vals)
    bins = np.clip(np.digitize(map_vals, edges[1:-1], right=False), 0, 9)
    top_mask = bins == 9
    top_enrich = float(energy_vals[top_mask].mean()) if np.any(top_mask) else float("nan")
    rho, _ = spearmanr(map_vals, energy_vals)
    return float(rho), top_enrich


def bootstrap_ci(values: np.ndarray, n_boot: int = N_BOOT, seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    n = values.shape[0]
    idx = rng.integers(0, n, size=(n_boot, n))
    means = values[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(lo), float(hi)


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    torch.manual_seed(args.seed)

    scenes = list_first_window_scenes(args.test_root, args.max_scenes)
    if not scenes:
        raise RuntimeError(f"No 11-frame scenes found under {args.test_root}")
    print(f"Using {len(scenes)} native-resolution scenes from {args.test_root}", flush=True)

    weights = Raft_Large_Weights.DEFAULT
    raft_transforms = weights.transforms()
    raft_model = raft_large(weights=weights).to(device).eval()

    model = build_model(args.stem, args.ckpt_dir, device)

    # rho_records[map_name] -> list of per-scene Spearman rho
    # enrich_records[map_name] -> list of per-scene top-decile enrichment
    rho_records: Dict[str, List[float]] = {name: [] for name in MAP_NAMES}
    enrich_records: Dict[str, List[float]] = {name: [] for name in MAP_NAMES}
    scene_names: List[str] = []

    for i, scene_dir in enumerate(scenes):
        seq_rgb, frame_paths = load_rgb_sequence(scene_dir)
        comp = compute_dalign_components(
            raft_model, raft_transforms, seq_rgb, frame_paths,
            args.neighbor_index, args.center_index, device,
        )
        d_n = comp["d_n"]
        contrast = comp["contrast"]
        lam = comp["lambda"]
        kappa = comp["kappa"]

        maps_native = {
            "d_n^2": d_n**2,
            "c^2 d_n^2": (contrast**2) * (d_n**2),
            "c^2 d_n^2 lambda": (contrast**2) * (d_n**2) * lam,
            "c^2 d_n^2 kappa(lambda,B)": (contrast**2) * (d_n**2) * kappa,
        }

        spad = make_spad_sequence(seq_rgb, args.seed + i)
        energy = dcn_offset_energy(model, spad.to(device), args.neighbor_index)
        norm_energy = energy / max(float(energy.mean()), 1e-8)

        factor_y = d_n.shape[0] // energy.shape[0]
        factor_x = d_n.shape[1] // energy.shape[1]
        if factor_y != factor_x or d_n.shape[0] % energy.shape[0] or d_n.shape[1] % energy.shape[1]:
            raise RuntimeError(f"{scene_dir.name}: cannot align native map {d_n.shape} with energy {energy.shape}")

        e_flat = norm_energy.reshape(-1)
        for name, m_native in maps_native.items():
            m_grid = downsample_mean_2d(m_native, factor_y).reshape(-1)
            rho, enrich = per_scene_stats(m_grid, e_flat)
            rho_records[name].append(rho)
            enrich_records[name].append(enrich)

        scene_names.append(scene_dir.name)
        print(f"[{i + 1:02d}/{len(scenes):02d}] {scene_dir.name} done", flush=True)

    del raft_model, model
    gc.collect()
    torch.cuda.empty_cache() if device.type == "cuda" else None

    results = {}
    for name in MAP_NAMES:
        rho_arr = np.array(rho_records[name], dtype=np.float64)
        enr_arr = np.array(enrich_records[name], dtype=np.float64)
        rho_lo, rho_hi = bootstrap_ci(rho_arr, seed=1)
        enr_lo, enr_hi = bootstrap_ci(enr_arr, seed=2)
        results[name] = {
            "spearman_rho_mean": float(rho_arr.mean()),
            "spearman_rho_ci95": [rho_lo, rho_hi],
            "top_decile_enrichment_mean": float(enr_arr.mean()),
            "top_decile_enrichment_ci95": [enr_lo, enr_hi],
            "per_scene_rho": rho_arr.tolist(),
            "per_scene_top_decile": enr_arr.tolist(),
        }

    # Paired comparison: Poisson (lambda) weighting vs exact finite-B (kappa) weighting
    rho_lam = np.array(rho_records["c^2 d_n^2 lambda"])
    rho_kap = np.array(rho_records["c^2 d_n^2 kappa(lambda,B)"])
    enr_lam = np.array(enrich_records["c^2 d_n^2 lambda"])
    enr_kap = np.array(enrich_records["c^2 d_n^2 kappa(lambda,B)"])
    d_rho = rho_kap - rho_lam
    d_enr = enr_kap - enr_lam
    results["_paired_kappa_minus_lambda"] = {
        "d_spearman_rho_mean": float(d_rho.mean()),
        "d_spearman_rho_ci95": list(bootstrap_ci(d_rho, seed=3)),
        "d_top_decile_enrichment_mean": float(d_enr.mean()),
        "d_top_decile_enrichment_ci95": list(bootstrap_ci(d_enr, seed=4)),
    }
    results["_meta"] = {
        "n_scenes": len(scene_names),
        "scene_names": scene_names,
        "stem": args.stem,
        "neighbor_index": args.neighbor_index,
        "center_index": args.center_index,
        "test_root": str(args.test_root),
    }

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out_json, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Saved: {args.out_json}", flush=True)

    print("\n=== Finite-B factor controls (H/8, 31 scenes) ===")
    for name in MAP_NAMES:
        r = results[name]
        print(f"{name:28s} rho={r['spearman_rho_mean']:.4f} "
              f"[{r['spearman_rho_ci95'][0]:.4f},{r['spearman_rho_ci95'][1]:.4f}]  "
              f"top-decile={r['top_decile_enrichment_mean']:.4f}x "
              f"[{r['top_decile_enrichment_ci95'][0]:.4f},{r['top_decile_enrichment_ci95'][1]:.4f}]")
    pr = results["_paired_kappa_minus_lambda"]
    print(f"\nkappa - lambda: d_rho={pr['d_spearman_rho_mean']:.4f} "
          f"CI{pr['d_spearman_rho_ci95']}  d_enrich={pr['d_top_decile_enrichment_mean']:.4f}x "
          f"CI{pr['d_top_decile_enrichment_ci95']}")


if __name__ == "__main__":
    main()
