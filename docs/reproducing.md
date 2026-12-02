# Reproducing the paper

Installation, checkpoint layout, full result tables, evaluation, and training commands for DUALQUANTA. Run commands from the repository root. See the [project overview](../README.md) and [project website](https://samuel-then-portfolio.netlify.app/projects/photon-limited-alignment/).

## Requirements

```bash
pip install -r requirements.txt
```

Key dependencies: `torch>=2.0`, `torchvision`, `numpy`, `opencv-python`, `scikit-image`, `lpips`, `pyyaml`, `tqdm`, `huggingface_hub`.

### Alignment analysis

The repository includes self-contained CLIs for the 31-scene DCN offset-energy analysis and the paper's linear p99-clipped `D_align` heatmap. See the [alignment analysis guide](analysis.md) for the equations, conventions, cache layout, and reproduction commands.

## Datasets

### i2-2kfps (primary benchmark)

224 train / 25 val / 31 test scenes · 512×1024 · 150 frames/scene · PNG · sRGB (γ=2.2)

Download from the official i2-2kfps release and place it so the root contains `train/`, `val/`, `test/` sub-folders.

### X4K1000FPS (zero-shot generalisation)

2160×4096 · used only for evaluation, not training.

Download from the official X4K1000FPS release and point `eval_x4k_color.py` at the `test/` sub-folder.

## Checkpoints

The released checkpoint collection is hosted on Hugging Face:
**[samuelthen/DUALQUANTA](https://huggingface.co/samuelthen/DUALQUANTA)**

Checkpoint directories retain their original table labels for compatibility: `table1_mono/` corresponds to main-paper Table 1, `table2_bayer/` to supplementary Table 6 and the RGGB-SPAD baseline in main-paper Table 2, and `table3_4_DUALQUANTA/` to the colour systems in main-paper Table 2 and supplementary Table 7. These legacy directory names are not the current paper's table numbering.

### Downloading checkpoints

**All at once (recommended):**
```bash
# CLI
huggingface-cli download samuelthen/DUALQUANTA \
    --local-dir . --include "checkpoints/**"
```

Or in Python:

```python
from huggingface_hub import snapshot_download
snapshot_download("samuelthen/DUALQUANTA", local_dir=".",
                  ignore_patterns=["*.md", "*.gitattributes"])
```

**Single file:**
```python
from huggingface_hub import hf_hub_download
path = hf_hub_download("samuelthen/DUALQUANTA",
                        "checkpoints/table1_mono/dcn_h8.pth")
```

### Checkpoint layout

```
checkpoints/
  table1_mono/               # Table 1 — mono SPAD depth sweep
    single_frame_nafnet.pth  # 35.28 dB
    no_align.pth             # 36.53 dB
    dcn_h2.pth               # 36.88 dB
    dcn_h4.pth               # 37.10 dB
    dcn_h8.pth               # 37.14 dB  ← paper default
    dcn_h16.pth              # 36.54 dB
    spynet_dcn.pth           # 37.14 dB
    cascading_dcn.pth        # 37.34 dB
    oracle_flow.pth          # 38.72 dB  (requires GT frames)
    quiver_retrained.pth     # 30.68 dB  (QUIVER baseline, 627 MB)

  table2_bayer/              # Supplementary Table 6 — Bayer SPAD depth sweep (RGGB→RGB)
    no_align.pth             # 33.15 dB
    dcn_h2.pth               # 33.46 dB
    dcn_h4.pth               # 33.69 dB
    dcn_h8.pth               # 33.72 dB
    dcn_h16.pth              # 33.36 dB
    rggb_luma_dcn_h8.pth     # 35.38 dB  (RGGB→luma luma PSNR, SSIM 0.896)

  table3_4_DUALQUANTA/       # Main Table 2 / supplementary Table 7 — colour systems
    stage1_mono_dcn_h8.pth   # Stage-1 backbone (shared by all Stage-2 models)
    cmos_only.pth            # 25.79 dB  (additional CMOS-only ablation)
    DUALQUANTA_T1_stage2.pth   # 33.57 dB  (T_c=1)
    DUALQUANTA_T3_stage2.pth   # 34.33 dB  (T_c=3) ← main-paper Table 2 default
    DUALQUANTA_T5_stage2.pth   # 34.07 dB  (T_c=5)
    DUALQUANTA_T7_stage2.pth   # 33.72 dB  (T_c=7)
    DUALQUANTA_T9_stage2.pth   # 33.66 dB  (T_c=9)
    DUALQUANTA_T11_stage2.pth  # 33.64 dB  (T_c=11)
```

## Reproducing Paper Results

### Table 1 — Monochrome SPAD (luma PSNR)

```bash
python evaluate.py \
    --ckpt      checkpoints/table1_mono/<checkpoint>.pth \
    --test_root /path/to/i2-2kfps_v1_png/test \
    --sliding_window
```

| Checkpoint | Params (M) | GFLOPs | I2 PSNR | I2 SSIM | X4K PSNR | X4K SSIM |
|---|---:|---:|---:|---:|---:|---:|
| `single_frame_nafnet.pth` | 4.28 | 3.6 | 35.28 | 0.886 | 35.17 | 0.908 |
| `no_align.pth` | 4.29 | 6.3 | 36.53 | 0.918 | 36.07 | 0.919 |
| `dcn_h2.pth` | 4.38 | 19.5 | 36.88 | 0.922 | 36.54 | 0.923 |
| `dcn_h4.pth` | 4.56 | 19.8 | 37.10 | 0.925 | 36.63 | 0.926 |
| `dcn_h8.pth` (selected) | 5.15 | 22.4 | **37.14** | 0.924 | **36.89** | 0.929 |
| `dcn_h16.pth` | 7.28 | 26.2 | 36.54 | 0.910 | 36.50 | 0.923 |
| `spynet_dcn.pth` | 4.67 | 34.4 | 37.14 | 0.926 | 36.84 | 0.928 |
| `cascading_dcn.pth` | 5.53 | 44.2 | 37.34 | 0.927 | 37.03 | 0.931 |
| `oracle_flow.pth` (clean-input reference) | — | — | 38.72 | 0.941 | 39.13 | 0.956 |
| `quiver_retrained.pth` (matched protocol) | 156.75 | 5556 | 30.68 | 0.895 | 24.72 | 0.888 |

X4K results are zero-shot. H/4–H/8 is an empirical plateau: the small in-domain ordering reverses under a second training seed. The selected H/8 model uses about 30× fewer parameters and 248× fewer reported FLOPs than protocol-matched QUIVER. This is a within-protocol comparison; published results under different acquisition, training, and evaluation protocols are listed separately in supplementary Table 4.

> `oracle_flow.pth` requires clean ground-truth frames for RAFT optical flow and cannot be run with `evaluate.py` alone. Use a full evaluation script that provides clean frames.

### Supplementary Table 6 — Bayer SPAD → RGB

RGGB SPAD input, full-colour RGB output (`sensor=rggb`, `target=rgb`, `out_ch=3`):

```bash
python evaluate.py \
    --ckpt        checkpoints/table2_bayer/<checkpoint>.pth \
    --test_root   /path/to/i2-2kfps_v1_png/test \
    --sensor_mode rggb \
    --sliding_window
```

| Checkpoint | Alignment | PSNR ↑ | SSIM ↑ | LPIPS ↓ |
|---|---|---:|---:|---:|
| `no_align.pth` | none | 33.15 | 0.861 | 0.249 |
| `dcn_h2.pth` | DCN H/2 | 33.46 | 0.868 | **0.238** |
| `dcn_h4.pth` | DCN H/4 | 33.69 | 0.868 | 0.240 |
| `dcn_h8.pth` | DCN H/8 | **33.72** | 0.868 | 0.244 |
| `dcn_h16.pth` | DCN H/16 | 33.36 | 0.855 | 0.262 |

**Bayer→luma baseline** (`rggb_luma_dcn_h8.pth`, RGGB input / luma output, luma PSNR):

```bash
python evaluate.py \
    --ckpt        checkpoints/table2_bayer/rggb_luma_dcn_h8.pth \
    --test_root   /path/to/i2-2kfps_v1_png/test \
    --sensor_mode rggb \
    --sliding_window
# Expected: 35.38 dB luma PSNR / SSIM 0.896
```

### Main-paper Table 2 — Colour sensing systems

| System | PSNR ↑ | SSIM ↑ | LPIPS ↓ |
|---|---:|---:|---:|
| RGGB-SPAD H/8 | 33.72 | 0.868 | 0.244 |
| DUALQUANTA (T_c=3) | **34.33** | **0.911** | **0.190** |

DUALQUANTA improves RGB PSNR by 0.61 dB with the additional full-flux CMOS guide. Separately, the monochrome H/8 pathway achieves 37.14 dB achromatic PSNR versus 35.38 dB for RGGB-SPAD reconstructed to luma, a 1.76 dB pathway difference. Achromatic and RGB PSNR measure different targets.

The paper also reports a **separate released-checkpoint gQIR diagnostic** (31.15 dB, 0.829 SSIM, 0.208 LPIPS). It uses gQIR's published 3.5-PPP convention and perceptual objective, with scene-wise affine calibration fitted to the clean target. It is not a protocol-matched or deployable calibration comparison; see supplementary Table 5 for raw and calibrated scores.

Evaluate a colour checkpoint with its matching guide window:

```bash
python eval_sliding_lpips.py \
    --ckpt      checkpoints/table3_4_DUALQUANTA/<stage2_checkpoint>.pth \
    --stage1    checkpoints/table3_4_DUALQUANTA/stage1_mono_dcn_h8.pth \
    --test_root /path/to/i2-2kfps_v1_png/test \
    --cmos_t    <T>
```

**Additional CMOS-only and long-window baselines:**

| Model | `--ckpt` | `--cmos_t` | PSNR |
|---|---|---|---|
| CMOS-only | `cmos_only.pth` | 11 | 25.79 |
| DUALQUANTA | `DUALQUANTA_T11_stage2.pth` | 11 | 33.64 |

### Supplementary Table 7 — CMOS integration window sweep

| `--ckpt` | `--cmos_t` | PSNR ↑ | SSIM ↑ | LPIPS ↓ |
|---|---:|---:|---:|---:|
| `DUALQUANTA_T1_stage2.pth` | 1 | 33.57 | 0.909 | 0.200 |
| `DUALQUANTA_T3_stage2.pth` | 3 | **34.33** | **0.911** | **0.190** |
| `DUALQUANTA_T5_stage2.pth` | 5 | 34.07 | 0.909 | **0.190** |
| `DUALQUANTA_T7_stage2.pth` | 7 | 33.72 | 0.908 | 0.192 |
| `DUALQUANTA_T9_stage2.pth` | 9 | 33.66 | 0.909 | 0.193 |
| `DUALQUANTA_T11_stage2.pth` | 11 | 33.64 | 0.907 | 0.193 |

The SPAD burst stays fixed at 11 frames; each guide window has a separately trained ColorUNet. The T_c=3–5 region balances guide noise and motion smear. Supplementary Table 8 reports a direct-RGB head using the same dual-sensor inputs (34.25 dB, 0.910 SSIM, 0.192 LPIPS), isolating the modest extra benefit of intensity–chromaticity factorization.

### Zero-shot X4K (2160×4096)

```bash
python eval_x4k_color.py \
    --ckpt      checkpoints/table3_4_DUALQUANTA/DUALQUANTA_T3_stage2.pth \
    --stage1    checkpoints/table3_4_DUALQUANTA/stage1_mono_dcn_h8.pth \
    --test_root /path/to/X4K1000FPS/test \
    --cmos_t    3
```

### Smoke Test

Runs all 23 checkpoints on the first temporal window of each test scene (~2 min/model). Useful as a quick sanity check after downloading:

```bash
python misc/smoke_test.py --device cuda:0 --data_root /path/to/i2-2kfps_v1_png
```

Expected output: all models PASS (within ±1.5 dB of paper values) except `oracle_flow` (SKIP — requires GT frames) and `quiver_retrained` (WARN — first-window bias within ±2.5 dB).

## Training

### Stage 1 — SPADNet

```bash
# Monochrome (Table 1 default: DCN at H/8)
python train.py \
    --config    configs/mono/dcn_h8.yaml \
    --data_root /path/to/i2-2kfps_v1_png \
    --ckpt_dir  runs/dcn_h8

# Bayer RGGB→RGB (supplementary Table 6 / main Table 2 baseline)
python train.py \
    --config    configs/bayer/dcn_h8.yaml \
    --data_root /path/to/i2-2kfps_v1_png \
    --ckpt_dir  runs/bayer_dcn_h8

# Bayer RGGB→luma (Stage-1 luma baseline)
python train.py \
    --config    configs/bayer/rggb_luma_dcn_h8.yaml \
    --data_root /path/to/i2-2kfps_v1_png \
    --ckpt_dir  runs/rggb_luma_dcn_h8
```

All configs are in `configs/mono/` and `configs/bayer/`. CLI flags override YAML values.

### Stage 2 — ColorUNet

```bash
# DUALQUANTA T_c=3 (main-paper Table 2)
python train_color.py \
    --ablation    3 \
    --config      configs/color/DUALQUANTA_T3.yaml \
    --data_root   /path/to/i2-2kfps_v1_png \
    --stage1_ckpt checkpoints/table3_4_DUALQUANTA/stage1_mono_dcn_h8.pth \
    --ckpt_dir    runs/DUALQUANTA_T3

# CMOS-only ablation
python train_color.py \
    --ablation    1 \
    --config      configs/color/cmos_only.yaml \
    --data_root   /path/to/i2-2kfps_v1_png \
    --stage1_ckpt checkpoints/table3_4_DUALQUANTA/stage1_mono_dcn_h8.pth \
    --ckpt_dir    runs/cmos_only
```

Ablation modes: `1` = CMOS-only · `2` = CMOS + luma direct · `3` = DUALQUANTA (softmax fusion) · `4` = guided alignment.
