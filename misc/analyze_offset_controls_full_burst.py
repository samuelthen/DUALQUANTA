#!/usr/bin/env python3
"""Reproduce original source-grid Supplement F.5--F.7 offset controls.

For the first 11-frame burst of every I2-2000FPS test scene, the script
aligns all ten neighbours to frame 6.  It computes one within-pair Spearman
correlation and top-decile offset-energy enrichment per neighbour, averages
those ten values within scene, then obtains 95% confidence intervals by
bootstrapping the 31 scenes.  RAFT and reconstruction checkpoints are local
inputs; this script never downloads weights.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

import numpy as np
import torch
from scipy.stats import spearmanr

from src.analysis import offset_energy as analysis
from src.analysis.checkpoints import load_mono_model
from src.analysis.raft import load_raft_large
from plot_offset_energy_vs_dalign_full_burst import (
    CENTER_INDEX,
    NEIGHBOR_INDICES,
    SPAD_SEED,
    all_neighbor_offset_energies,
    bootstrap_ci,
    nanmean_without_warning,
    pair_decile_curve,
)


ROOT = REPOSITORY_ROOT
MAP_LABELS = {
    "gradient_energy": "Gradient energy ||grad lambda||^2",
    "relative_contrast": "Relative contrast c^2",
    "geometry": "Geometry (c d_n)^2",
    "full_dalign": "Full D_align",
    "shuffled_dalign": "Within-pair shuffled D_align",
}
N_RESAMPLES = 20_000
BOOTSTRAP_SEED = 20260728


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test-root", type=Path, required=True)
    parser.add_argument("--ckpt-dir", type=Path, required=True)
    parser.add_argument("--raft-ckpt", type=Path, required=True)
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=ROOT / "runs" / "offset_controls_full_burst",
    )
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--max-scenes", type=int, default=31)
    parser.add_argument("--bootstrap-resamples", type=int, default=N_RESAMPLES)
    parser.add_argument("--seed", type=int, default=BOOTSTRAP_SEED)
    return parser.parse_args()


def paired_ci(values: np.ndarray, resamples: int, seed: int) -> tuple[float, float]:
    low, high = bootstrap_ci(values[:, None], resamples, seed)
    return float(low[0]), float(high[0])


def summarize_scene_values(
    scene_values: dict[str, np.ndarray],
    resamples: int,
    seed: int,
) -> dict[str, dict[str, object]]:
    summary: dict[str, dict[str, object]] = {}
    for index, (name, values) in enumerate(scene_values.items()):
        low, high = bootstrap_ci(values[:, None], resamples, seed + index)
        summary[name] = {
            "mean": float(np.nanmean(values)),
            "ci95": [float(low[0]), float(high[0])],
            "per_scene": values.tolist(),
        }
    return summary


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    rng = np.random.default_rng(args.seed)
    scenes = analysis.list_first_window_scenes(args.test_root, args.max_scenes)
    if not scenes:
        raise RuntimeError(f"No 11-frame scenes found under {args.test_root}")

    raft_model, raft_transforms = load_raft_large(args.raft_ckpt, device)
    model = load_mono_model("dcn_h8", args.ckpt_dir, device)
    map_names = tuple(MAP_LABELS)
    pair_rho = {name: np.full((len(scenes), len(NEIGHBOR_INDICES)), np.nan) for name in map_names}
    pair_top = {name: np.full((len(scenes), len(NEIGHBOR_INDICES)), np.nan) for name in map_names}

    for scene_index, scene_dir in enumerate(scenes):
        sequence, frame_paths = analysis.load_rgb_sequence(scene_dir)
        spad = analysis.make_spad_sequence(sequence, SPAD_SEED + scene_index).to(device).float()
        energies = all_neighbor_offset_energies(model, spad)
        for pair_index, neighbor_index in enumerate(NEIGHBOR_INDICES):
            component = analysis.compute_dalign_components(
                raft_model,
                raft_transforms,
                sequence,
                frame_paths,
                neighbor_index,
                CENTER_INDEX,
                device,
            )
            maps = {
                "gradient_energy": component["grad_mag"] ** 2,
                "relative_contrast": component["contrast"] ** 2,
                "geometry": (component["contrast"] * component["d_n"]) ** 2,
                "full_dalign": component["D_align"],
            }
            # The reported null permutes the pooled alignment-grid map.
            # Preserve the float32 map precision used by the original caches.
            maps = {
                name: analysis.downsample_mean_2d(native_map, 8).astype(np.float32)
                for name, native_map in maps.items()
            }
            maps["shuffled_dalign"] = rng.permutation(maps["full_dalign"].reshape(-1)).reshape(
                maps["full_dalign"].shape
            )
            energy = energies[pair_index]
            normalized_energy = energy.reshape(-1) / max(float(energy.mean()), analysis.EPS)
            for name, grid in maps.items():
                values = grid.reshape(-1)
                pair_rho[name][scene_index, pair_index] = float(spearmanr(values, normalized_energy).statistic)
                pair_top[name][scene_index, pair_index] = pair_decile_curve(grid, energy)[-1]
        print(f"[{scene_index + 1:02d}/{len(scenes):02d}] {scene_dir.name}", flush=True)

    scene_rho = {name: nanmean_without_warning(values, axis=1) for name, values in pair_rho.items()}
    scene_top = {name: nanmean_without_warning(values, axis=1) for name, values in pair_top.items()}
    rho_summary = summarize_scene_values(scene_rho, args.bootstrap_resamples, args.seed + 20)
    top_summary = summarize_scene_values(scene_top, args.bootstrap_resamples, args.seed)

    comparisons = {
        "full_minus_gradient_rho": scene_rho["full_dalign"] - scene_rho["gradient_energy"],
        "full_minus_contrast_rho": scene_rho["full_dalign"] - scene_rho["relative_contrast"],
        "full_minus_geometry_rho": scene_rho["full_dalign"] - scene_rho["geometry"],
        "full_minus_geometry_top_decile": scene_top["full_dalign"] - scene_top["geometry"],
    }
    comparison_summary = {
        name: {
            "mean": float(np.nanmean(values)),
            "ci95": list(paired_ci(values, args.bootstrap_resamples, args.seed + (100, 101, 102, 106)[index])),
        }
        for index, (name, values) in enumerate(comparisons.items())
    }

    args.out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "protocol": {
            "n_scenes": len(scenes),
            "neighbor_frames": [index + 1 for index in NEIGHBOR_INDICES],
            "center_frame": CENTER_INDEX + 1,
            "bootstrap_resamples": args.bootstrap_resamples,
            "seed": args.seed,
            "diagnostic_coordinates": "original_neighbor_grid_without_transport",
        },
        "labels": MAP_LABELS,
        "spearman": rho_summary,
        "top_decile_enrichment": top_summary,
        "paired_comparisons": comparison_summary,
    }
    json_path = args.out_dir / "offset_controls_full_burst.json"
    json_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="ascii")

    csv_path = args.out_dir / "offset_controls_full_burst.csv"
    with csv_path.open("w", newline="", encoding="ascii") as handle:
        writer = csv.writer(handle)
        writer.writerow(["scene", "neighbor_frame", "diagnostic", "spearman_rho", "top_decile_enrichment"])
        for scene_index, scene_dir in enumerate(scenes):
            for pair_index, neighbor_index in enumerate(NEIGHBOR_INDICES):
                for name in map_names:
                    writer.writerow([
                        scene_dir.name,
                        neighbor_index + 1,
                        MAP_LABELS[name],
                        f"{pair_rho[name][scene_index, pair_index]:.8f}",
                        f"{pair_top[name][scene_index, pair_index]:.8f}",
                    ])

    print("\nSupplement Table 12 controls:")
    for name in map_names:
        value = rho_summary[name]
        print(f"  {MAP_LABELS[name]}: {value['mean']:.4f} {value['ci95']}")
    print("\nSupplement Sec. F.7 top-decile control:")
    for name in ("geometry", "full_dalign"):
        value = top_summary[name]
        print(f"  {MAP_LABELS[name]}: {value['mean']:.4f}x {value['ci95']}")
    print(f"Saved: {json_path}")
    print(f"Saved: {csv_path}")


if __name__ == "__main__":
    main()
