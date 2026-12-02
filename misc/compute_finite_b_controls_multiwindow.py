#!/usr/bin/env python3
"""Finite-B factor controls, repeated across multiple temporal windows per scene.

Same four-map ladder as compute_finite_b_controls.py:

    M1 = d_n^2
    M2 = c^2 * d_n^2
    M3 = c^2 * d_n^2 * lambda            (naive Poisson weighting)
    M4 = c^2 * d_n^2 * kappa(lambda, B)  (exact finite-B weighting; == full D_align)

but instead of a single frame-1-to-frame-6 pair per scene, each 150-frame test
scene is sampled with 10 non-overlapping (neighbor, center) pairs 5 frames
apart: (0,5), (10,15), (20,25), ..., (90,95). Each pair defines its own local
11-frame window (neighbor at local position 0, center at local position 5,
i.e. window [start, start+10]) so the RAFT pair, SPAD simulation, and DCN
offset energy are all recomputed fresh per window -- nothing is reused across
windows within a scene.

Two aggregations are reported:
  - "scene-mean": average the 10 per-window statistics within each scene first,
    then bootstrap over the 31 scenes (preserves the paper's scene-level
    resampling unit).
  - "pooled": treat all 31*10=310 (scene, window) samples as the resampling
    unit directly (tighter CI, ignores within-scene correlation).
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
from typing import Dict, List, Tuple

import numpy as np
import torch
from PIL import Image
from scipy.stats import spearmanr
from torchvision.models.optical_flow import Raft_Large_Weights, raft_large

os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".matplotlib-cache"))

from src.analysis.offset_energy import (
    compute_dalign_components,
    dcn_offset_energy,
    downsample_mean_2d,
    list_first_window_scenes,
    make_decile_edges,
    make_spad_sequence,
)
from src.models.net import SPADNet
from src.utils import load_checkpoint, load_config

WINDOW_LEN = 11
LOCAL_NEIGHBOR = 0
LOCAL_CENTER = 5
MAP_NAMES = ["d_n^2", "c^2 d_n^2", "c^2 d_n^2 lambda", "c^2 d_n^2 kappa(lambda,B)"]
N_BOOT = 20000


def parse_args() -> argparse.Namespace:
    out_dir = ROOT / "runs" / "finite_b_controls"
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--test-root", type=Path,
                    default=Path("/data/spad/i2-2kfps_v1/i2-2kfps_v1_png/test"))
    p.add_argument("--max-scenes", type=int, default=31)
    p.add_argument("--window-starts", type=int, nargs="+",
                    default=list(range(0, 91, 10)))
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--ckpt-dir", type=Path, default=ROOT / "checkpoints" / "table1_mono")
    p.add_argument("--stem", default="dcn_h8")
    p.add_argument("--out-json", type=Path, default=out_dir / "finite_b_controls_multiwindow.json")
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


def load_rgb_window(scene_dir: Path, start: int, length: int = WINDOW_LEN) -> Tuple[np.ndarray, List[Path]]:
    paths = sorted(Path(scene_dir).glob("*.png"))
    sub_paths = paths[start:start + length]
    if len(sub_paths) < length:
        raise RuntimeError(f"{scene_dir}: window [{start}, {start + length}) exceeds {len(paths)} frames")
    frames = [np.asarray(Image.open(p).convert("RGB"), dtype=np.float32) / 255.0 for p in sub_paths]
    return np.stack(frames, axis=0), sub_paths


def per_window_stats(map_vals: np.ndarray, energy_vals: np.ndarray) -> Tuple[float, float]:
    edges = make_decile_edges(map_vals)
    bins = np.clip(np.digitize(map_vals, edges[1:-1], right=False), 0, 9)
    top_mask = bins == 9
    top_enrich = float(energy_vals[top_mask].mean()) if np.any(top_mask) else float("nan")
    rho, _ = spearmanr(map_vals, energy_vals)
    return float(rho), top_enrich


def bootstrap_ci(values: np.ndarray, n_boot: int = N_BOOT, seed: int = 0) -> Tuple[float, float]:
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
    # list_first_window_scenes filters on >=11 frames; re-verify each scene has
    # enough frames for the largest requested window.
    max_start = max(args.window_starts)
    scenes = [s for s in scenes if len(list(s.glob("*.png"))) >= max_start + WINDOW_LEN]
    if not scenes:
        raise RuntimeError(f"No scenes under {args.test_root} with >= {max_start + WINDOW_LEN} frames")
    print(f"Using {len(scenes)} scenes x {len(args.window_starts)} windows "
          f"= {len(scenes) * len(args.window_starts)} (scene,window) samples", flush=True)

    weights = Raft_Large_Weights.DEFAULT
    raft_transforms = weights.transforms()
    raft_model = raft_large(weights=weights).to(device).eval()
    model = build_model(args.stem, args.ckpt_dir, device)

    # per-map: list of dicts {scene, window_start, rho, enrich}
    per_sample: Dict[str, List[dict]] = {name: [] for name in MAP_NAMES}

    for si, scene_dir in enumerate(scenes):
        for wi, start in enumerate(args.window_starts):
            seq_rgb, frame_paths = load_rgb_window(scene_dir, start)
            comp = compute_dalign_components(
                raft_model, raft_transforms, seq_rgb, frame_paths,
                LOCAL_NEIGHBOR, LOCAL_CENTER, device,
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

            seed = args.seed + si * 1000 + wi
            spad = make_spad_sequence(seq_rgb, seed)
            energy = dcn_offset_energy(model, spad.to(device), LOCAL_NEIGHBOR)
            norm_energy = energy / max(float(energy.mean()), 1e-8)

            factor_y = d_n.shape[0] // energy.shape[0]
            factor_x = d_n.shape[1] // energy.shape[1]
            if factor_y != factor_x or d_n.shape[0] % energy.shape[0] or d_n.shape[1] % energy.shape[1]:
                raise RuntimeError(f"{scene_dir.name}@{start}: cannot align {d_n.shape} with energy {energy.shape}")

            e_flat = norm_energy.reshape(-1)
            for name, m_native in maps_native.items():
                m_grid = downsample_mean_2d(m_native, factor_y).reshape(-1)
                rho, enrich = per_window_stats(m_grid, e_flat)
                per_sample[name].append({
                    "scene": scene_dir.name, "window_start": start,
                    "rho": rho, "top_decile": enrich,
                })

        print(f"[{si + 1:02d}/{len(scenes):02d}] {scene_dir.name}: {len(args.window_starts)} windows done", flush=True)

    del raft_model, model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    scene_names = [s.name for s in scenes]
    results = {}
    for name in MAP_NAMES:
        recs = per_sample[name]
        rho_pooled = np.array([r["rho"] for r in recs])
        enr_pooled = np.array([r["top_decile"] for r in recs])

        # scene-mean aggregation: average over windows within each scene first
        rho_scene_mean = np.array([
            np.mean([r["rho"] for r in recs if r["scene"] == sn]) for sn in scene_names
        ])
        enr_scene_mean = np.array([
            np.mean([r["top_decile"] for r in recs if r["scene"] == sn]) for sn in scene_names
        ])

        rho_sm_lo, rho_sm_hi = bootstrap_ci(rho_scene_mean, seed=1)
        enr_sm_lo, enr_sm_hi = bootstrap_ci(enr_scene_mean, seed=2)
        rho_pl_lo, rho_pl_hi = bootstrap_ci(rho_pooled, seed=3)
        enr_pl_lo, enr_pl_hi = bootstrap_ci(enr_pooled, seed=4)

        results[name] = {
            "scene_mean": {
                "spearman_rho_mean": float(rho_scene_mean.mean()),
                "spearman_rho_ci95": [rho_sm_lo, rho_sm_hi],
                "top_decile_enrichment_mean": float(enr_scene_mean.mean()),
                "top_decile_enrichment_ci95": [enr_sm_lo, enr_sm_hi],
            },
            "pooled": {
                "spearman_rho_mean": float(rho_pooled.mean()),
                "spearman_rho_ci95": [rho_pl_lo, rho_pl_hi],
                "top_decile_enrichment_mean": float(enr_pooled.mean()),
                "top_decile_enrichment_ci95": [enr_pl_lo, enr_pl_hi],
            },
            "per_sample": recs,
        }

    # Paired comparison: Poisson (lambda) vs exact finite-B (kappa), scene-mean unit
    def scene_mean_arr(name, key):
        recs = per_sample[name]
        return np.array([np.mean([r[key] for r in recs if r["scene"] == sn]) for sn in scene_names])

    rho_lam = scene_mean_arr("c^2 d_n^2 lambda", "rho")
    rho_kap = scene_mean_arr("c^2 d_n^2 kappa(lambda,B)", "rho")
    enr_lam = scene_mean_arr("c^2 d_n^2 lambda", "top_decile")
    enr_kap = scene_mean_arr("c^2 d_n^2 kappa(lambda,B)", "top_decile")
    d_rho = rho_kap - rho_lam
    d_enr = enr_kap - enr_lam
    results["_paired_kappa_minus_lambda_scene_mean"] = {
        "d_spearman_rho_mean": float(d_rho.mean()),
        "d_spearman_rho_ci95": list(bootstrap_ci(d_rho, seed=5)),
        "d_top_decile_enrichment_mean": float(d_enr.mean()),
        "d_top_decile_enrichment_ci95": list(bootstrap_ci(d_enr, seed=6)),
    }
    results["_meta"] = {
        "n_scenes": len(scene_names),
        "window_starts": args.window_starts,
        "n_samples": len(scene_names) * len(args.window_starts),
        "scene_names": scene_names,
        "stem": args.stem,
        "test_root": str(args.test_root),
    }

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out_json, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Saved: {args.out_json}", flush=True)

    print("\n=== Finite-B factor controls, multi-window (H/8, 31 scenes x 10 windows) ===")
    for name in MAP_NAMES:
        sm = results[name]["scene_mean"]
        pl = results[name]["pooled"]
        print(f"{name:28s} scene-mean rho={sm['spearman_rho_mean']:.4f} "
              f"[{sm['spearman_rho_ci95'][0]:.4f},{sm['spearman_rho_ci95'][1]:.4f}]  "
              f"top-decile={sm['top_decile_enrichment_mean']:.4f}x "
              f"[{sm['top_decile_enrichment_ci95'][0]:.4f},{sm['top_decile_enrichment_ci95'][1]:.4f}]")
        print(f"{'':28s} pooled     rho={pl['spearman_rho_mean']:.4f} "
              f"[{pl['spearman_rho_ci95'][0]:.4f},{pl['spearman_rho_ci95'][1]:.4f}]  "
              f"top-decile={pl['top_decile_enrichment_mean']:.4f}x "
              f"[{pl['top_decile_enrichment_ci95'][0]:.4f},{pl['top_decile_enrichment_ci95'][1]:.4f}]")
    pr = results["_paired_kappa_minus_lambda_scene_mean"]
    print(f"\nkappa - lambda (scene-mean): d_rho={pr['d_spearman_rho_mean']:.4f} "
          f"CI{pr['d_spearman_rho_ci95']}  d_enrich={pr['d_top_decile_enrichment_mean']:.4f}x "
          f"CI{pr['d_top_decile_enrichment_ci95']}")


if __name__ == "__main__":
    main()
