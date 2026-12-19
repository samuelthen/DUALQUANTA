#!/usr/bin/env python3
"""Render a before/after GIF from actual DUALQUANTA checkpoint predictions.

The input panel shows one accumulated-Bernoulli SPAD frame. Reconstruction
uses that same simulated 11-frame burst and its simulated CMOS colour guide.
No ground-truth image is used in place of a model prediction.

Run from the repository root, for example:
    python misc/create_restoration_gif.py --test-root /path/to/test \
        --stage1 checkpoints/table3_4_DUALQUANTA/stage1_mono_dcn_h8.pth \
        --stage2 checkpoints/table3_4_DUALQUANTA/DUALQUANTA_T3_stage2.pth \
        --labels "Playing cards" "Clock"
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "dualquanta-matplotlib"))

import numpy as np
import torch
from matplotlib import get_data_path
from PIL import Image, ImageDraw, ImageFont

from src.analysis.offset_energy import load_rgb_sequence
from src.data.simulation import scene_stats, simulate_cmos, simulate_spad
from src.utils import load_checkpoint
from train_color import ColorUNet, load_stage1


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test-root", type=Path, required=True)
    parser.add_argument("--stage1", type=Path, required=True)
    parser.add_argument("--stage2", type=Path, required=True)
    parser.add_argument("--scenes", nargs="+", default=["test_00022", "test_00024"])
    parser.add_argument("--labels", nargs="+")
    parser.add_argument("--cmos-t", type=int, default=3, choices=[1, 3, 5, 7, 9, 11])
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--width", type=int, default=960)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--out", type=Path, default=ROOT / "assets" / "restoration.gif")
    parser.add_argument("--preview-dir", type=Path, help="Optional PNGs for visual inspection.")
    args = parser.parse_args()
    if args.labels and len(args.labels) != len(args.scenes):
        parser.error("Provide one --labels entry per scene")
    if args.width < 640 or args.width % 2:
        parser.error("--width must be even and at least 640")
    return args


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def image_from_array(array):
    values = np.rint(np.clip(array, 0, 1) * 255).astype(np.uint8)
    return Image.fromarray(values).convert("RGB")


@torch.inference_mode()
def predict_examples(args):
    for path in (args.stage1, args.stage2):
        if not path.is_file():
            raise FileNotFoundError(path)
    device = torch.device(args.device)
    if device.type == "cpu":
        torch.set_num_threads(3)
    torch.manual_seed(args.seed)
    stage1 = load_stage1(str(args.stage1), device)
    if stage1 is None:
        raise RuntimeError("A trained Stage-1 checkpoint is required")
    checkpoint = load_checkpoint(str(args.stage2), "cpu")
    mode = checkpoint.get("mode", "cmos_luma_softmax")
    if mode != "cmos_luma_softmax":
        raise ValueError(f"Expected the factorized DUALQUANTA checkpoint, got {mode}")
    stage2 = ColorUNet(mode=mode, bc=checkpoint.get("bc", 32)).to(device).eval()
    stage2.load_state_dict(checkpoint["model"], strict=True)
    examples = []
    for index, scene in enumerate(args.scenes):
        sequence, paths = load_rgb_sequence(args.test_root / scene)
        if sequence.shape[1] % 16 or sequence.shape[2] % 16:
            raise ValueError("Scene dimensions must be multiples of 16")
        np.random.seed(args.seed + index)
        linear, alpha, percentile = scene_stats(sequence, 3.25, 5)
        spad = simulate_spad(linear, alpha, 7, 5, percentile, sensor_mode="mono")
        cmos = simulate_cmos(linear, alpha, 2.0, cmos_t=args.cmos_t)
        spad_tensor = torch.from_numpy(spad["spad_mono_seq"]).unsqueeze(0).to(device)
        cmos_tensor = torch.from_numpy(cmos["cmos_packed"]).unsqueeze(0).to(device)
        luma, _ = stage1(spad_tensor)
        prediction = stage2(cmos_tensor, luma.float())
        restored = prediction[0].float().div(max(float(alpha), 1e-8)).clamp(0, 1).pow(1 / 2.2)
        restored = restored.permute(1, 2, 0).cpu().numpy()
        center = spad["spad_mono_seq"][5]
        white = max(float(np.percentile(center, 99.5)), 1e-8)
        before = image_from_array(center / white)
        after = image_from_array(restored)
        label = args.labels[index] if args.labels else scene
        examples.append((label, before, after))
        if args.preview_dir:
            args.preview_dir.mkdir(parents=True, exist_ok=True)
            before.save(args.preview_dir / f"{scene}_input.png")
            after.save(args.preview_dir / f"{scene}_restored.png")
        print(f"Rendered {scene}: {before.size[0]}x{before.size[1]}", flush=True)
    return examples


def make_animation(examples, width, cmos_t):
    padding, top, bottom = 24, 88, 68
    image_width = width - 2 * padding
    image_height = round(image_width * examples[0][1].height / examples[0][1].width)
    size = (width, top + image_height + bottom)
    fonts = Path(get_data_path()) / "fonts" / "ttf"

    def font(points, bold=False):
        return ImageFont.truetype(str(fonts / ("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf")), points)

    title_font, scene_font = font(29, True), font(19)
    label_font, small_font = font(15, True), font(16)
    subtitle_font = font(17)
    frames, durations = [], []
    preview_indices = []
    for index, (label, before, after) in enumerate(examples):
        before = before.resize((image_width, image_height), Image.Resampling.LANCZOS)
        after = after.resize((image_width, image_height), Image.Resampling.LANCZOS)
        base = Image.new("RGB", size, "white")
        draw = ImageDraw.Draw(base)
        draw.text((padding, 16), "DUALQUANTA", font=title_font, fill="#0f172a")
        draw.text((padding, 54), "Photon-limited video restoration", font=subtitle_font, fill="#64748b")
        scene_label = f"{label}   {index + 1:02d} / {len(examples):02d}"
        draw.text((width - padding - draw.textlength(scene_label, font=scene_font), 29), scene_label,
                  font=scene_font, fill="#475569")
        footer = top + image_height + 14
        draw.text((padding, footer), f"11-frame SPAD burst + {cmos_t}-frame CMOS colour guide",
                  font=subtitle_font, fill="#334155")
        draw.text((padding, footer + 26), "Simulated measurements  |  Input shows one center frame",
                  font=small_font, fill="#64748b")

        def frame(split):
            result = base.copy()
            result.paste(after, (padding, top))
            if split:
                result.paste(before.crop((0, 0, split, image_height)), (padding, top))
            d = ImageDraw.Draw(result)
            for text, left, available, fill, color in [
                ("NOISY SPAD INPUT", padding + 14, split, "#17212b", "white"),
                ("RESTORED", width - padding - 139, image_width - split, "#ecfeff", "#155e75"),
            ]:
                label_width = int(d.textlength(text, font=label_font)) + 24
                if available > label_width + 24:
                    if text == "RESTORED":
                        left = width - padding - label_width - 14
                    d.rounded_rectangle((left, top + 14, left + label_width, top + 47), radius=7, fill=fill)
                    d.text((left + 12, top + 21), text, font=label_font, fill=color)
            if 0 < split < image_width:
                x, y = padding + split, top + image_height // 2
                d.line((x, top, x, top + image_height - 1), fill="#22d3ee", width=2)
                d.ellipse((x - 18, y - 18, x + 18, y + 18), fill="#0e7490", outline="white", width=2)
                d.line([(x - 5, y - 5), (x - 10, y), (x - 5, y + 5)], fill="white", width=2)
                d.line([(x + 5, y - 5), (x + 10, y), (x + 5, y + 5)], fill="white", width=2)
            d.rectangle((padding, top, width - padding - 1, top + image_height - 1), outline="#e2e8f0")
            return result

        def add(split, duration):
            frames.append(frame(split))
            durations.append(duration)

        add(image_width, 1000)
        for step in range(1, 29):
            t = step / 28
            add(round(image_width * (1 - t * t * (3 - 2 * t))), 40)
        preview_indices.append(len(frames) - 15)
        add(0, 1400)
        for step in range(1, 29):
            t = step / 28
            add(round(image_width * t * t * (3 - 2 * t)), 40)
        add(image_width, 300)
    # A common palette avoids colour flicker between the wipe frames.
    atlas = Image.new("RGB", (size[0], size[1] * len(examples) * 2))
    for index in range(len(examples)):
        for j, offset in enumerate((0, 29)):
            atlas.paste(frames[index * 59 + offset], (0, (index * 2 + j) * size[1]))
    palette = atlas.quantize(colors=256, method=Image.Quantize.MEDIANCUT)
    indexed = [image.quantize(palette=palette, dither=Image.Dither.NONE) for image in frames]
    return indexed, durations, frames, preview_indices


def main():
    args = parse_args()
    examples = predict_examples(args)
    indexed, durations, frames, preview_indices = make_animation(examples, args.width, args.cmos_t)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    indexed[0].save(args.out, save_all=True, append_images=indexed[1:], duration=durations,
                    loop=0, disposal=1, optimize=True)
    metadata = {
        "description": "Before/after wipes of actual model predictions on simulated I2-2000FPS inputs",
        "scenes": args.scenes, "frame_window": [1, 11], "center_frame": 6,
        "spad_frames": 11, "spad_bins": 7, "ppp": 3.25, "cmos_frames": args.cmos_t,
        "cmos_read_noise_electrons": 2.0, "seed_per_scene": [args.seed + i for i in range(len(args.scenes))],
        "stage1_checkpoint": args.stage1.name, "stage1_sha256": digest(args.stage1),
        "stage2_checkpoint": args.stage2.name, "stage2_sha256": digest(args.stage2),
        "input_display": "single center SPAD frame divided by its 99.5th percentile, clipped to [0,1]",
        "restored_display": "actual RGB prediction divided by alpha, clipped to [0,1], gamma 1/2.2",
        "size": list(indexed[0].size), "duration_ms": sum(durations),
    }
    args.out.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n")
    if args.preview_dir:
        frames[0].save(args.preview_dir / "first_frame.png")
        frames[29].save(args.preview_dir / "restored_frame.png")
        for i, index in enumerate(preview_indices):
            frames[index].save(args.preview_dir / f"wipe_{i + 1}.png")
    print(f"Saved {args.out} ({args.out.stat().st_size / 1024**2:.2f} MiB)", flush=True)


if __name__ == "__main__":
    main()
