#!/usr/bin/env python3
"""Compare DCN offset allocation across scales using the complete 11-frame burst.

For every test scene, all ten non-center frames are aligned to frame 6. Each
neighbor pair is normalized and binned independently by its own D_align
deciles. The ten pair-level curves are averaged within a scene before a paired
31-scene bootstrap is used to form confidence intervals.
"""

from __future__ import annotations

import argparse
import csv
import gc
import os
import tempfile
from pathlib import Path
import sys

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("MPLCONFIGDIR", os.path.join(tempfile.gettempdir(), "dualquanta-matplotlib"))

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from scipy.ndimage import sobel

from src.analysis import offset_energy as analysis
from src.analysis.checkpoints import load_mono_model
from src.analysis.raft import load_raft_large
from src.data.simulation import scene_stats

ROOT = REPOSITORY_ROOT
MODEL_STEMS = analysis.MODEL_STEMS
MODEL_SCALES = {
    "dcn_h2": 2,
    "dcn_h4": 4,
    "dcn_h8": 8,
    "dcn_h16": 16,
}
N_SCENES = 31
N_BINS = 10
N_RESAMPLES = 20_000
BOOTSTRAP_SEED = 20260728
SPAD_SEED = 1234
CENTER_INDEX = analysis.HALF_WIN
NEIGHBOR_INDICES = tuple(
    index for index in range(analysis.SEQ_LEN) if index != CENTER_INDEX
)
GAMMA = 2.2
EPS = 1e-8


def parse_args() -> argparse.Namespace:
    out_dir = ROOT / "runs" / "offset_energy_dalign_full_burst"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test-root", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=out_dir)
    parser.add_argument(
        "--ckpt-dir",
        type=Path,
        required=True,
        help="Directory containing the local Table 1 monochrome checkpoints.",
    )
    parser.add_argument(
        "--raft-ckpt",
        type=Path,
        required=True,
        help="Local RAFT-Large weights for the offline D_align diagnostic.",
    )
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--max-scenes", type=int, default=N_SCENES)
    parser.add_argument("--bootstrap-resamples", type=int, default=N_RESAMPLES)
    return parser.parse_args()


def raft_flow(
    model,
    transforms,
    frame_paths: list[Path],
    neighbor_index: int,
    device: torch.device,
) -> np.ndarray:
    neighbor = torch.from_numpy(
        np.asarray(Image.open(frame_paths[neighbor_index]).convert("RGB")).copy()
    ).permute(2, 0, 1).unsqueeze(0)
    center = torch.from_numpy(
        np.asarray(Image.open(frame_paths[CENTER_INDEX]).convert("RGB")).copy()
    ).permute(2, 0, 1).unsqueeze(0)
    neighbor, center = transforms(neighbor, center)
    with torch.no_grad():
        return (
            model(neighbor.to(device), center.to(device))[-1][0]
            .float()
            .cpu()
            .numpy()
        )


def dalign_native(
    linear: np.ndarray,
    alpha: float,
    flow: np.ndarray,
    neighbor_index: int,
) -> np.ndarray:
    lam = alpha * linear[neighbor_index].sum(axis=-1)
    gx = sobel(lam, axis=1) / 8.0
    gy = sobel(lam, axis=0) / 8.0
    grad_mag = np.sqrt(gx * gx + gy * gy)
    contrast = grad_mag / (lam + EPS)
    d_n = (flow[0] * gx + flow[1] * gy) / (grad_mag + EPS)
    return np.clip(
        (contrast * d_n) ** 2 * analysis.kappa(lam, analysis.BINS),
        0.0,
        None,
    )


def load_or_compute_dalign_pyramid(
    cache_path: Path,
    seq: np.ndarray,
    frame_paths: list[Path],
    raft_model,
    transforms,
    device: torch.device,
) -> dict[str, np.ndarray]:
    expected = {f"dalign_{stem}" for stem in MODEL_STEMS}
    if cache_path.is_file():
        cached = np.load(cache_path)
        if expected.issubset(cached.files):
            return {stem: cached[f"dalign_{stem}"] for stem in MODEL_STEMS}

    linear = np.clip(seq, 0.0, 1.0).astype(np.float64) ** GAMMA
    alpha = analysis.PPP / max(float(linear.sum(axis=-1).mean()), EPS)
    pyramids = {
        stem: np.empty(
            (
                len(NEIGHBOR_INDICES),
                seq.shape[1] // scale,
                seq.shape[2] // scale,
            ),
            dtype=np.float32,
        )
        for stem, scale in MODEL_SCALES.items()
    }
    for pair_index, neighbor_index in enumerate(NEIGHBOR_INDICES):
        flow = raft_flow(
            raft_model,
            transforms,
            frame_paths,
            neighbor_index,
            device,
        )
        d_align = dalign_native(linear, alpha, flow, neighbor_index)
        for stem, scale in MODEL_SCALES.items():
            pyramids[stem][pair_index] = analysis.downsample_mean_2d(
                d_align, scale
            ).astype(np.float32)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cache_path,
        neighbor_indices=np.asarray(NEIGHBOR_INDICES),
        **{f"dalign_{stem}": values for stem, values in pyramids.items()},
    )
    return pyramids


@torch.no_grad()
def all_neighbor_offset_energies(model, spad_seq: torch.Tensor) -> np.ndarray:
    """Extract ten neighbor-to-center offset-energy maps in one predictor pass."""
    _, f0, batch, length, height, width = model._enc_batch(spad_seq)
    if model.mode == "dcn_h2":
        scale, channels, encoded = 2, model.c1, f0
    elif model.mode == "dcn_h4":
        encoded, _ = model.dn1(f0)
        scale, channels = 4, model.c2
    elif model.mode == "dcn_h8":
        encoded, _ = model.dn1(f0)
        encoded, _ = model.dn2(encoded)
        scale, channels = 8, model.c3
    elif model.mode == "dcn_h16":
        encoded, _ = model.dn1(f0)
        encoded, _ = model.dn2(encoded)
        encoded, _ = model.dn3(encoded)
        scale, channels = 16, model.c4
    else:
        raise ValueError(f"Unsupported mode: {model.mode}")

    features = list(
        encoded.reshape(
            batch,
            length,
            channels,
            height // scale,
            width // scale,
        ).unbind(1)
    )
    neighbors = torch.cat([features[index] for index in NEIGHBOR_INDICES], dim=0)
    center = features[CENTER_INDEX].expand(len(NEIGHBOR_INDICES), -1, -1, -1)
    align = model.align
    offsets = align.oc2(align.lr(align.oc1(torch.cat([neighbors, center], dim=1))))
    offsets = offsets[:, :144]
    dy = offsets[:, 0::2]
    dx = offsets[:, 1::2]
    return (dx.square() + dy.square()).mean(dim=1).float().cpu().numpy()


def load_or_compute_energy(
    cache_path: Path,
    model,
    spad: torch.Tensor,
) -> np.ndarray:
    if cache_path.is_file():
        cached = np.load(cache_path)
        if "energy" in cached.files:
            return cached["energy"]
    energy = all_neighbor_offset_energies(model, spad).astype(np.float32)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cache_path,
        energy=energy,
        neighbor_indices=np.asarray(NEIGHBOR_INDICES),
    )
    return energy


def pair_decile_curve(d_align: np.ndarray, energy: np.ndarray) -> np.ndarray:
    if d_align.shape != energy.shape:
        raise ValueError(
            f"D_align {d_align.shape} does not match offset energy {energy.shape}"
        )
    values = d_align.reshape(-1)
    normalized = energy.reshape(-1) / max(float(np.mean(energy)), EPS)
    edges = analysis.make_decile_edges(values)
    assignments = analysis.assign_bins(values, edges)
    curve = np.full(N_BINS, np.nan, dtype=np.float64)
    for bin_index in range(N_BINS):
        selected = assignments == bin_index
        if np.any(selected):
            curve[bin_index] = float(np.mean(normalized[selected]))
    return curve


def bootstrap_ci(
    scene_values: np.ndarray,
    resamples: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    indices = rng.integers(
        0, scene_values.shape[0], size=(resamples, scene_values.shape[0])
    )
    draws = np.nanmean(scene_values[indices], axis=1)
    return (
        np.nanpercentile(draws, 2.5, axis=0),
        np.nanpercentile(draws, 97.5, axis=0),
    )


def nanmean_without_warning(values: np.ndarray, axis: int) -> np.ndarray:
    """Compute a NaN-aware mean while preserving genuinely empty slices."""
    counts = np.sum(np.isfinite(values), axis=axis)
    totals = np.nansum(values, axis=axis)
    return np.divide(
        totals,
        counts,
        out=np.full_like(totals, np.nan, dtype=np.float64),
        where=counts > 0,
    )


def save_csv(
    path: Path,
    scene_names: np.ndarray,
    pair_curves: dict[str, np.ndarray],
    scene_curves: dict[str, np.ndarray],
    means: dict[str, np.ndarray],
    intervals: dict[str, tuple[np.ndarray, np.ndarray]],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="ascii") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "scene",
                "method",
                "neighbor_frame",
                "decile",
                "pair_normalized_offset_energy",
                "scene_ten_pair_mean",
                "pooled_scene_mean",
                "ci_low",
                "ci_high",
            ]
        )
        for stem in MODEL_STEMS:
            low, high = intervals[stem]
            for scene_index, scene_name in enumerate(scene_names.astype(str)):
                for pair_index, neighbor_index in enumerate(NEIGHBOR_INDICES):
                    for bin_index in range(N_BINS):
                        writer.writerow(
                            [
                                scene_name,
                                analysis.LABELS[stem],
                                neighbor_index + 1,
                                bin_index + 1,
                                f"{pair_curves[stem][scene_index, pair_index, bin_index]:.8f}",
                                f"{scene_curves[stem][scene_index, bin_index]:.8f}",
                                f"{means[stem][bin_index]:.8f}",
                                f"{low[bin_index]:.8f}",
                                f"{high[bin_index]:.8f}",
                            ]
                        )


def plot_results(
    path: Path,
    means: dict[str, np.ndarray],
    intervals: dict[str, tuple[np.ndarray, np.ndarray]],
) -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
            "font.size": 15,
            "axes.titlesize": 20,
            "axes.labelsize": 17,
            "legend.fontsize": 15,
            "xtick.labelsize": 14,
            "ytick.labelsize": 14,
            "axes.linewidth": 1.4,
            "xtick.major.width": 1.4,
            "ytick.major.width": 1.4,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    x = np.arange(1, N_BINS + 1)
    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    fig.subplots_adjust(left=0.19, right=0.98, bottom=0.19, top=0.84)
    for stem in MODEL_STEMS:
        mean = means[stem]
        low, high = intervals[stem]
        ax.plot(
            x,
            mean,
            marker=analysis.MARKERS[stem],
            color=analysis.COLORS[stem],
            linewidth=2.2,
            markersize=5.5,
            label=analysis.LABELS[stem],
        )
        ax.fill_between(
            x,
            low,
            high,
            color=analysis.COLORS[stem],
            alpha=0.11,
            linewidth=0,
        )
    ax.axhline(1.0, color="#777777", linewidth=1.0, linestyle="--")
    ax.set(
        xlim=(1, N_BINS),
        xticks=x,
        xlabel=r"within-pair $D_{\mathrm{align}}$ decile",
        ylabel=r"Offset-energy enrichment ($\times$ pair mean)",
        title="Full-burst offset allocation (31 scenes)",
    )
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, ncol=2)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=300)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    if device.type == "cpu":
        torch.set_num_threads(min(12, os.cpu_count() or 1))
    torch.manual_seed(SPAD_SEED)
    scenes = analysis.list_first_window_scenes(args.test_root, args.max_scenes)
    if not scenes:
        raise RuntimeError(f"No scenes found under {args.test_root}")
    scene_names = np.asarray([scene.name for scene in scenes])
    n_scenes = len(scenes)
    n_pairs = len(NEIGHBOR_INDICES)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    raft_model, transforms = load_raft_large(args.raft_ckpt, device)
    dalign_by_scene: dict[str, dict[str, np.ndarray]] = {}
    spad_by_scene: dict[str, torch.Tensor] = {}
    for scene_index, scene_dir in enumerate(scenes):
        seq, frame_paths = analysis.load_rgb_sequence(scene_dir)
        d_cache = args.out_dir / "dalign_pyramid_cache" / f"{scene_dir.name}.npz"
        dalign_by_scene[scene_dir.name] = load_or_compute_dalign_pyramid(
            d_cache,
            seq,
            frame_paths,
            raft_model,
            transforms,
            device,
        )
        spad_by_scene[scene_dir.name] = analysis.make_spad_sequence(
            seq, SPAD_SEED + scene_index
        )
        print(
            f"[D_align {scene_index + 1:02d}/{n_scenes:02d}] {scene_dir.name}",
            flush=True,
        )
    del raft_model
    gc.collect()

    pair_curves = {
        stem: np.full((n_scenes, n_pairs, N_BINS), np.nan, dtype=np.float64)
        for stem in MODEL_STEMS
    }
    for stem in MODEL_STEMS:
        model = None
        energy_paths = [
            args.out_dir / "energy_cache" / stem / f"{scene.name}.npz"
            for scene in scenes
        ]
        if not all(path.is_file() for path in energy_paths):
            model = load_mono_model(stem, args.ckpt_dir, device)
        for scene_index, scene_dir in enumerate(scenes):
            energy_path = energy_paths[scene_index]
            energy = load_or_compute_energy(
                energy_path,
                model,
                spad_by_scene[scene_dir.name].to(device).float(),
            )
            d_values = dalign_by_scene[scene_dir.name][stem]
            if energy.shape != d_values.shape:
                raise AssertionError(
                    f"{scene_dir.name} {stem}: energy {energy.shape}, "
                    f"D_align {d_values.shape}"
                )
            for pair_index in range(n_pairs):
                pair_curves[stem][scene_index, pair_index] = pair_decile_curve(
                    d_values[pair_index],
                    energy[pair_index],
                )
            print(
                f"[{stem} {scene_index + 1:02d}/{n_scenes:02d}] "
                f"{scene_dir.name}",
                flush=True,
            )
        del model
        gc.collect()

    scene_curves = {
        stem: nanmean_without_warning(pair_curves[stem], axis=1)
        for stem in MODEL_STEMS
    }
    means = {
        stem: np.nanmean(scene_curves[stem], axis=0) for stem in MODEL_STEMS
    }
    intervals = {
        stem: bootstrap_ci(
            scene_curves[stem],
            args.bootstrap_resamples,
            BOOTSTRAP_SEED + model_index,
        )
        for model_index, stem in enumerate(MODEL_STEMS)
    }

    png_path = args.out_dir / "offset_energy_vs_dalign_full_burst_all_scales.png"
    pdf_path = png_path.with_suffix(".pdf")
    csv_path = args.out_dir / "offset_energy_vs_dalign_full_burst_all_scales.csv"
    stats_path = args.out_dir / "offset_energy_vs_dalign_full_burst_all_scales.npz"
    plot_results(png_path, means, intervals)
    plot_results(pdf_path, means, intervals)
    save_csv(
        csv_path,
        scene_names,
        pair_curves,
        scene_curves,
        means,
        intervals,
    )
    np.savez_compressed(
        stats_path,
        scene_names=scene_names,
        neighbor_indices=np.asarray(NEIGHBOR_INDICES),
        model_stems=np.asarray(MODEL_STEMS),
        **{f"{stem}_pair_curves": pair_curves[stem] for stem in MODEL_STEMS},
        **{f"{stem}_scene_curves": scene_curves[stem] for stem in MODEL_STEMS},
        **{f"{stem}_mean": means[stem] for stem in MODEL_STEMS},
        **{f"{stem}_ci_low": intervals[stem][0] for stem in MODEL_STEMS},
        **{f"{stem}_ci_high": intervals[stem][1] for stem in MODEL_STEMS},
    )
    for stem in MODEL_STEMS:
        low, high = intervals[stem]
        print(
            f"{analysis.LABELS[stem]} top decile: {means[stem][-1]:.4f}x "
            f"[{low[-1]:.4f}, {high[-1]:.4f}]",
            flush=True,
        )
    print(f"Saved PNG: {png_path}")
    print(f"Saved PDF: {pdf_path}")
    print(f"Saved CSV: {csv_path}")
    print(f"Saved stats: {stats_path}")


if __name__ == "__main__":
    main()
