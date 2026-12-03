#!/usr/bin/env python3
"""Plot SpyNet-guided DCN offset allocation versus D_align over full bursts.

The plotted SpyNet-guided quantity is the final deformable-convolution offset,
including both the tiled SpyNet flow prior and the learned DCN residual. It is
not raw SpyNet optical flow.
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

from src.analysis import offset_energy as analysis
from src.analysis.checkpoints import load_mono_model

import plot_offset_energy_vs_dalign_full_burst as full_burst


ROOT = REPOSITORY_ROOT
MODEL_STEM = "spynet_dcn"
N_BINS = full_burst.N_BINS
N_RESAMPLES = full_burst.N_RESAMPLES
BOOTSTRAP_SEED = 20260729
SPAD_SEED = full_burst.SPAD_SEED
CENTER_INDEX = full_burst.CENTER_INDEX
NEIGHBOR_INDICES = full_burst.NEIGHBOR_INDICES
EPS = full_burst.EPS
DIRECT_LABEL = "Direct DCN H/2"
GUIDED_LABEL = "SpyNet-guided DCN H/2"
DIRECT_COLOR = "#7c3aed"
GUIDED_COLOR = "#ea580c"
COMBINED_GUIDED_COLOR = "#f59e0b"


def parse_args() -> argparse.Namespace:
    base_dir = ROOT / "runs" / "offset_energy_dalign_full_burst"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test-root", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=base_dir)
    parser.add_argument(
        "--ckpt-dir",
        type=Path,
        required=True,
        help="Directory containing the local Table 1 monochrome checkpoints.",
    )
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--max-scenes", type=int, default=full_burst.N_SCENES)
    parser.add_argument("--bootstrap-resamples", type=int, default=N_RESAMPLES)
    return parser.parse_args()


@torch.no_grad()
def all_guided_offset_energies(
    model,
    spad_seq: torch.Tensor,
) -> np.ndarray:
    """Return final flow-prior-plus-residual offset energy for all ten pairs."""
    raw, f0, batch, length, height, width = model._enc_batch(spad_seq)
    raw4 = raw.reshape(batch, length, 4, height // 2, width // 2)
    features = list(
        f0.reshape(
            batch,
            length,
            model.c1,
            height // 2,
            width // 2,
        ).unbind(1)
    )
    denoised = [
        model.denoiser(raw4[:, frame_index]).mean(1, keepdim=True).float()
        for frame_index in range(length)
    ]
    center_image = denoised[CENTER_INDEX]
    center_feature = features[CENTER_INDEX]
    align = model.align
    energies = []
    for neighbor_index in NEIGHBOR_INDICES:
        flow = model.spynet(
            denoised[neighbor_index],
            center_image,
        ).clamp(-64.0, 64.0)
        predictor = align.oc2(
            align.lr(
                align.oc1(
                    torch.cat(
                        [features[neighbor_index], center_feature],
                        dim=1,
                    )
                )
            )
        )
        residual = predictor[:, : align.GK * 2]
        offsets = align._prior(flow) + residual
        dy = offsets[:, 0::2]
        dx = offsets[:, 1::2]
        energies.append(
            (dx.square() + dy.square()).mean(dim=1)[0].float().cpu().numpy()
        )
    return np.stack(energies).astype(np.float32)


def load_or_compute_guided_energy(
    path: Path,
    model,
    spad: torch.Tensor,
) -> np.ndarray:
    if path.is_file():
        cached = np.load(path)
        if "energy" in cached.files:
            return cached["energy"]
    energy = all_guided_offset_energies(model, spad)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        energy=energy,
        neighbor_indices=np.asarray(NEIGHBOR_INDICES),
        quantity=np.asarray("final_spynet_prior_plus_dcn_residual"),
    )
    return energy


def load_direct_h2(
    path: Path,
    scene_names: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    stats = np.load(path)
    cached_names = stats["scene_names"].astype(str)
    if not np.array_equal(cached_names, scene_names.astype(str)):
        raise ValueError("Direct-H/2 cache scene order does not match this run")
    return stats["dcn_h2_pair_curves"], stats["dcn_h2_scene_curves"]


def save_csv(
    path: Path,
    scene_names: np.ndarray,
    guided_pair: np.ndarray,
    guided_scene: np.ndarray,
    guided_mean: np.ndarray,
    guided_ci: tuple[np.ndarray, np.ndarray],
    direct_pair: np.ndarray,
    direct_scene: np.ndarray,
    direct_mean: np.ndarray,
    direct_ci: tuple[np.ndarray, np.ndarray],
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
        methods = (
            (
                GUIDED_LABEL,
                guided_pair,
                guided_scene,
                guided_mean,
                guided_ci,
            ),
            (
                DIRECT_LABEL,
                direct_pair,
                direct_scene,
                direct_mean,
                direct_ci,
            ),
        )
        for label, pair_values, scene_values, mean, interval in methods:
            low, high = interval
            for scene_index, scene_name in enumerate(scene_names.astype(str)):
                for pair_index, neighbor_index in enumerate(NEIGHBOR_INDICES):
                    for bin_index in range(N_BINS):
                        pair_value = (
                            f"{pair_values[scene_index, pair_index, bin_index]:.8f}"
                        )
                        writer.writerow(
                            [
                                scene_name,
                                label,
                                neighbor_index + 1,
                                bin_index + 1,
                                pair_value,
                                f"{scene_values[scene_index, bin_index]:.8f}",
                                f"{mean[bin_index]:.8f}",
                                f"{low[bin_index]:.8f}",
                                f"{high[bin_index]:.8f}",
                            ]
                        )


def plot(
    path: Path,
    guided_mean: np.ndarray,
    guided_ci: tuple[np.ndarray, np.ndarray],
    direct_mean: np.ndarray,
    direct_ci: tuple[np.ndarray, np.ndarray],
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
    for mean, interval, label, color, marker in (
        (direct_mean, direct_ci, DIRECT_LABEL, DIRECT_COLOR, "o"),
        (guided_mean, guided_ci, GUIDED_LABEL, GUIDED_COLOR, "s"),
    ):
        low, high = interval
        ax.plot(
            x,
            mean,
            marker=marker,
            color=color,
            linewidth=2.6,
            markersize=6.5,
            label=label,
        )
        ax.fill_between(
            x,
            low,
            high,
            color=color,
            alpha=0.14,
            linewidth=0,
        )
    ax.axhline(1.0, color="#777777", linewidth=1.2, linestyle="--")
    ax.set(
        xlim=(1, N_BINS),
        xticks=x,
        xlabel=r"within-pair $D_{\mathrm{align}}$ decile",
        ylabel=r"Offset enrichment ($\times$ pair mean)",
        title="Full-burst H/2 offset allocation (31 scenes)",
    )
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="upper left")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=300)
    plt.close(fig)


def plot_all_scales_with_guided(
    path: Path,
    direct_stats,
    guided_mean: np.ndarray,
    guided_ci: tuple[np.ndarray, np.ndarray],
) -> None:
    """Add the final SpyNet-guided offsets to the four-scale direct-DCN graph."""
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
            "font.size": 15,
            "axes.titlesize": 20,
            "axes.labelsize": 17,
            "legend.fontsize": 14,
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
    fig, ax = plt.subplots(figsize=(9.2, 5.8))
    fig.subplots_adjust(left=0.18, right=0.98, bottom=0.19, top=0.84)
    for stem in analysis.MODEL_STEMS:
        mean = direct_stats[f"{stem}_mean"]
        low = direct_stats[f"{stem}_ci_low"]
        high = direct_stats[f"{stem}_ci_high"]
        ax.plot(
            x,
            mean,
            marker=analysis.MARKERS[stem],
            color=analysis.COLORS[stem],
            linewidth=2.4,
            markersize=6,
            label=analysis.LABELS[stem],
        )
        ax.fill_between(
            x,
            low,
            high,
            color=analysis.COLORS[stem],
            alpha=0.10,
            linewidth=0,
        )
    ax.plot(
        x,
        guided_mean,
        marker="P",
        color=COMBINED_GUIDED_COLOR,
        linewidth=2.8,
        markersize=7,
        label=GUIDED_LABEL,
    )
    ax.fill_between(
        x,
        guided_ci[0],
        guided_ci[1],
        color=COMBINED_GUIDED_COLOR,
        alpha=0.15,
        linewidth=0,
    )
    ax.axhline(1.0, color="#777777", linewidth=1.2, linestyle="--")
    ax.set(
        xlim=(1, N_BINS),
        xticks=x,
        xlabel=r"within-pair $D_{\mathrm{align}}$ decile",
        ylabel=r"Offset enrichment ($\times$ pair mean)",
        title="Full-burst offset allocation (31 scenes)",
    )
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, ncol=3, loc="upper left")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=300)
    plt.close(fig)


def save_combined_summary(
    path: Path,
    direct_stats,
    guided_mean: np.ndarray,
    guided_ci: tuple[np.ndarray, np.ndarray],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="ascii") as handle:
        writer = csv.writer(handle)
        writer.writerow(["method", "decile", "mean", "ci_low", "ci_high"])
        for stem in analysis.MODEL_STEMS:
            mean = direct_stats[f"{stem}_mean"]
            low = direct_stats[f"{stem}_ci_low"]
            high = direct_stats[f"{stem}_ci_high"]
            for bin_index in range(N_BINS):
                writer.writerow(
                    [
                        analysis.LABELS[stem],
                        bin_index + 1,
                        f"{mean[bin_index]:.8f}",
                        f"{low[bin_index]:.8f}",
                        f"{high[bin_index]:.8f}",
                    ]
                )
        for bin_index in range(N_BINS):
            writer.writerow(
                [
                    GUIDED_LABEL,
                    bin_index + 1,
                    f"{guided_mean[bin_index]:.8f}",
                    f"{guided_ci[0][bin_index]:.8f}",
                    f"{guided_ci[1][bin_index]:.8f}",
                ]
            )


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    if device.type == "cpu":
        torch.set_num_threads(min(12, os.cpu_count() or 1))
    torch.manual_seed(SPAD_SEED)
    scenes = analysis.list_first_window_scenes(args.test_root, args.max_scenes)
    scene_names = np.asarray([scene.name for scene in scenes])
    n_scenes = len(scenes)
    guided_pair = np.full(
        (n_scenes, len(NEIGHBOR_INDICES), N_BINS),
        np.nan,
        dtype=np.float64,
    )

    direct_stats_path = (
        args.out_dir / "offset_energy_vs_dalign_full_burst_all_scales.npz"
    )
    if not direct_stats_path.is_file():
        raise FileNotFoundError(
            f"Run plot_offset_energy_vs_dalign_full_burst.py first: "
            f"{direct_stats_path}"
        )
    direct_pair, direct_scene = load_direct_h2(direct_stats_path, scene_names)

    model = load_mono_model(MODEL_STEM, args.ckpt_dir, device)
    for scene_index, scene_dir in enumerate(scenes):
        d_cache = args.out_dir / "dalign_pyramid_cache" / f"{scene_dir.name}.npz"
        if not d_cache.is_file():
            raise FileNotFoundError(
                f"Missing full-burst D_align cache: {d_cache}"
            )
        d_values = np.load(d_cache)["dalign_dcn_h2"]
        seq, _ = analysis.load_rgb_sequence(scene_dir)
        spad = analysis.make_spad_sequence(
            seq, SPAD_SEED + scene_index
        ).to(device).float()
        energy_path = (
            args.out_dir
            / "energy_cache"
            / MODEL_STEM
            / f"{scene_dir.name}.npz"
        )
        energy = load_or_compute_guided_energy(energy_path, model, spad)
        if energy.shape != d_values.shape:
            raise AssertionError(
                f"{scene_dir.name}: guided energy {energy.shape}, "
                f"D_align {d_values.shape}"
            )
        for pair_index in range(len(NEIGHBOR_INDICES)):
            guided_pair[scene_index, pair_index] = full_burst.pair_decile_curve(
                d_values[pair_index],
                energy[pair_index],
            )
        print(
            f"[SpyNet-guided {scene_index + 1:02d}/{n_scenes:02d}] "
            f"{scene_dir.name}",
            flush=True,
        )
    del model
    gc.collect()

    guided_scene = full_burst.nanmean_without_warning(guided_pair, axis=1)
    guided_mean = np.nanmean(guided_scene, axis=0)
    direct_mean = np.nanmean(direct_scene, axis=0)
    guided_ci = full_burst.bootstrap_ci(
        guided_scene,
        args.bootstrap_resamples,
        BOOTSTRAP_SEED,
    )
    direct_ci = full_burst.bootstrap_ci(
        direct_scene,
        args.bootstrap_resamples,
        BOOTSTRAP_SEED + 1,
    )

    stem = "spynet_guided_offset_vs_dalign_full_burst"
    png_path = args.out_dir / f"{stem}.png"
    pdf_path = args.out_dir / f"{stem}.pdf"
    csv_path = args.out_dir / f"{stem}.csv"
    stats_path = args.out_dir / f"{stem}.npz"
    combined_stem = "offset_energy_vs_dalign_full_burst_all_scales_with_spynet"
    combined_png = args.out_dir / f"{combined_stem}.png"
    combined_pdf = args.out_dir / f"{combined_stem}.pdf"
    combined_csv = args.out_dir / f"{combined_stem}.csv"
    plot(png_path, guided_mean, guided_ci, direct_mean, direct_ci)
    plot(pdf_path, guided_mean, guided_ci, direct_mean, direct_ci)
    direct_stats = np.load(direct_stats_path)
    plot_all_scales_with_guided(
        combined_png,
        direct_stats,
        guided_mean,
        guided_ci,
    )
    plot_all_scales_with_guided(
        combined_pdf,
        direct_stats,
        guided_mean,
        guided_ci,
    )
    save_combined_summary(
        combined_csv,
        direct_stats,
        guided_mean,
        guided_ci,
    )
    save_csv(
        csv_path,
        scene_names,
        guided_pair,
        guided_scene,
        guided_mean,
        guided_ci,
        direct_pair,
        direct_scene,
        direct_mean,
        direct_ci,
    )
    np.savez_compressed(
        stats_path,
        scene_names=scene_names,
        neighbor_indices=np.asarray(NEIGHBOR_INDICES),
        guided_pair_curves=guided_pair,
        guided_scene_curves=guided_scene,
        guided_mean=guided_mean,
        guided_ci_low=guided_ci[0],
        guided_ci_high=guided_ci[1],
        direct_scene_curves=direct_scene,
        direct_mean=direct_mean,
        direct_ci_low=direct_ci[0],
        direct_ci_high=direct_ci[1],
        guided_quantity=np.asarray("spynet_prior_plus_dcn_residual"),
    )
    print(
        f"{GUIDED_LABEL} top decile: {guided_mean[-1]:.4f}x "
        f"[{guided_ci[0][-1]:.4f}, {guided_ci[1][-1]:.4f}]"
    )
    print(
        f"{DIRECT_LABEL} top decile: {direct_mean[-1]:.4f}x "
        f"[{direct_ci[0][-1]:.4f}, {direct_ci[1][-1]:.4f}]"
    )
    print(f"Saved PNG: {png_path}")
    print(f"Saved PDF: {pdf_path}")
    print(f"Saved CSV: {csv_path}")
    print(f"Saved stats: {stats_path}")
    print(f"Saved combined PNG: {combined_png}")
    print(f"Saved combined PDF: {combined_pdf}")
    print(f"Saved combined CSV: {combined_csv}")


if __name__ == "__main__":
    main()
