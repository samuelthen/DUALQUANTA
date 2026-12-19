<div align="center">

# DUALQUANTA

### Where Displacement Evidence Survives: Photon-Limited Alignment in Few-Bit Quanta Video Restoration

**Samuel Shi Jie Then · Li Shen · Feng Zhang · Hirotaka Shinozaki**

**AAAI 2027 · Main Technical Track**

[![arXiv](https://img.shields.io/badge/arXiv-2612.07646-b31b1b)](https://arxiv.org/abs/2612.07646)
[![Project page](https://img.shields.io/badge/Project-Website-16803c)](https://samuel-then-portfolio.netlify.app/projects/photon-limited-alignment/)
[![Models](https://img.shields.io/badge/Hugging_Face-Models-ffcc4d)](https://huggingface.co/samuelthen/DUALQUANTA)

[Paper](https://arxiv.org/abs/2612.07646) · [PDF](https://arxiv.org/pdf/2612.07646) · [Project page](https://samuel-then-portfolio.netlify.app/projects/photon-limited-alignment/) · [OpenReview](https://openreview.net/forum?id=fphW08Gl4k) · [Models](https://huggingface.co/samuelthen/DUALQUANTA) · [Reproduction guide](docs/reproducing.md)

</div>

<p align="center">
  <img src="assets/restoration.gif" alt="Animated before-and-after comparison of noisy SPAD measurements and DUALQUANTA colour restoration on playing-card and clock scenes" width="760">
</p>

*Before/after wipes from actual model predictions on simulated measurements. The input view shows one SPAD frame; DUALQUANTA reconstructs colour from the 11-frame SPAD burst and a three-frame CMOS guide. [Recreate the GIF](misc/create_restoration_gif.py) with your local data and checkpoints.*

## News

- **2026-12-07:** The preprint is now available on [arXiv](https://arxiv.org/abs/2612.07646).
- **2026-12-02:** Our paper was accepted to the **AAAI-27 Main Technical Track**.

## Overview

Few-bit quanta video makes temporal alignment difficult because displacement evidence varies across the image. We derive a finite-B normal-displacement bound and study how learned alignment allocates its sampling support. A single deformable stage at **H/8** gives a compact restorer; the **H/4–H/8** region performs best across the tested alignment placements. DUALQUANTA adds an RGGB-CMOS colour guide to broadband SPAD reconstruction.

<p align="center">
  <img src="assets/teaser.png" alt="Quanta input, offline alignment detectability, and learned H/8 offset energy from Figure 1 of the paper" width="760">
</p>

*From photon information to learned alignment. The clean-reference detectability map is an offline diagnostic; restoration uses photon-counting measurements without clean-flow supervision.*

- **Measurement information:** a finite-B Cramér–Rao bound separates local aperture geometry from photon statistics.
- **Alignment support:** monochrome SPADNet H/8 reaches **37.14 dB** on I2-2000FPS and **36.89 dB** zero-shot on X4K1000FPS.
- **Colour sensing:** broadband SPAD + CMOS reaches **34.33 dB RGB PSNR**, versus **33.72 dB** for RGGB-SPAD, using a three-frame CMOS integration window.

## Installation

```bash
git clone https://github.com/samuelthen/DUALQUANTA.git
cd DUALQUANTA
pip install -r requirements.txt
```

Use Python with PyTorch ≥2.0 and a compatible torchvision build that supports `torchvision.ops.deform_conv2d`. The training and evaluation examples use a CUDA GPU.

## Pretrained models

Download the released checkpoints from [Hugging Face](https://huggingface.co/samuelthen/DUALQUANTA):

```python
from huggingface_hub import snapshot_download

snapshot_download(
    repo_id="samuelthen/DUALQUANTA",
    local_dir=".",
    allow_patterns=["checkpoints/**"],
)
```

| Model | Checkpoint |
|---|---|
| Monochrome SPADNet H/8 | [SPADNet](https://huggingface.co/samuelthen/DUALQUANTA/resolve/main/checkpoints/table1_mono/dcn_h8.pth) |
| RGGB-SPAD H/8 → RGB | [RGGB restorer](https://huggingface.co/samuelthen/DUALQUANTA/resolve/main/checkpoints/table2_bayer/dcn_h8.pth) |
| DUALQUANTA, T_c=3 | [Stage 1](https://huggingface.co/samuelthen/DUALQUANTA/resolve/main/checkpoints/table3_4_DUALQUANTA/stage1_mono_dcn_h8.pth) + [Stage 2](https://huggingface.co/samuelthen/DUALQUANTA/resolve/main/checkpoints/table3_4_DUALQUANTA/DUALQUANTA_T3_stage2.pth) |

Checkpoint paths retain their original table labels. The [reproduction guide](docs/reproducing.md#checkpoints) maps them to the current paper and lists all variants.

## Evaluation

Place I2-2000FPS under a directory containing `train/`, `val/`, and `test/`. The [dataset instructions](docs/reproducing.md#datasets) also describe zero-shot X4K evaluation.

**Monochrome SPADNet H/8:**

```bash
python evaluate.py \
    --ckpt checkpoints/table1_mono/dcn_h8.pth \
    --test_root /path/to/i2-2kfps_v1_png/test \
    --sliding_window
```

**DUALQUANTA colour reconstruction:**

```bash
python eval_sliding_lpips.py \
    --ckpt checkpoints/table3_4_DUALQUANTA/DUALQUANTA_T3_stage2.pth \
    --stage1 checkpoints/table3_4_DUALQUANTA/stage1_mono_dcn_h8.pth \
    --test_root /path/to/i2-2kfps_v1_png/test \
    --cmos_t 3
```

The SPAD burst always contains **11 frames**. `--cmos_t 3` sets the CMOS guide's integration window independently. For all checkpoints, X4K evaluation, smoke checks, and complete result tables, see [Reproducing the paper](docs/reproducing.md).

## Results

**Monochrome restoration — main-paper Table 1:**

| Method | I2 PSNR ↑ | I2 SSIM ↑ | X4K PSNR ↑ | X4K SSIM ↑ |
|---|---:|---:|---:|---:|
| Protocol-matched QUIVER | 30.68 | 0.895 | 24.72 | 0.888 |
| SPADNet H/8 | **37.14** | **0.924** | **36.89** | **0.929** |

X4K is evaluated zero-shot. The matched QUIVER result uses the shared forward model, photon-domain target, and evaluator; it is separate from comparisons under prior works' original protocols.

**RGB reconstruction — main-paper Table 2:**

| System | PSNR ↑ | SSIM ↑ | LPIPS ↓ |
|---|---:|---:|---:|
| RGGB-SPAD H/8 | 33.72 | 0.868 | 0.244 |
| DUALQUANTA, T_c=3 | **34.33** | **0.911** | **0.190** |

**Model complexity at 256×256, batch 1, 11 SPAD frames:**

| Model | Parameters (M) | GFLOPs |
|---|---:|---:|
| Monochrome SPADNet H/8 | 5.15 | 22.4 |
| RGGB-SPAD H/8 → RGB | 5.15 | 22.4 |
| DUALQUANTA, both stages | 9.43 | 26.04 |

Counts follow the paper's convention: one multiply–accumulate counts as one operation; unsupported operations, including deformable convolution, are omitted by the `fvcore` helper. They are not latency measurements.

The sensing study simulates calibrated, synchronized, co-registered sensors receiving independent full flux. DUALQUANTA adds a CMOS sensor and photon budget, so the RGB comparison does not hold total photons or sensor count fixed. See the paper for assumptions and limitations.

## Training

```bash
# Stage 1: monochrome SPADNet H/8
python train.py \
    --config configs/mono/dcn_h8.yaml \
    --data_root /path/to/i2-2kfps_v1_png \
    --ckpt_dir runs/dcn_h8

# Stage 2: colour network with the pretrained Stage 1 frozen
python train_color.py \
    --ablation 3 \
    --config configs/color/DUALQUANTA_T3.yaml \
    --data_root /path/to/i2-2kfps_v1_png \
    --stage1_ckpt checkpoints/table3_4_DUALQUANTA/stage1_mono_dcn_h8.pth \
    --ckpt_dir runs/DUALQUANTA_T3
```

See the [training guide](docs/reproducing.md#training) for Bayer and colour ablations. Configurations are in [`configs/`](configs/), and model implementations are in [`src/models/`](src/models/).

## Repository structure

```text
DUALQUANTA/
├── configs/                  # Monochrome, Bayer, and colour configurations
├── src/                      # Models, simulation, datasets, losses, and metrics
├── docs/                     # Reproduction and analysis documentation
├── assets/                   # README figures
├── misc/                     # Supplementary analysis and visualization utilities
├── train.py                  # SPADNet training
├── train_color.py            # Colour-network training
├── train_quiver.py           # Protocol-matched QUIVER training
├── evaluate.py               # Monochrome and Bayer evaluation
├── eval_sliding_lpips.py      # Colour evaluation
└── eval_x4k_color.py          # Zero-shot colour evaluation
```

Supplementary tools are indexed in [`misc/README.md`](misc/README.md). The [alignment analysis guide](docs/analysis.md#full-burst-paper-analysis) includes commands for all-ten-neighbor DCN curves, SPyNet-guided offsets, and H/8 spatial controls with scene-bootstrap intervals. See [per-scene results](docs/per_scene_results.md) for detailed supporting material.

## Citation

The [arXiv preprint](https://arxiv.org/abs/2612.07646) is available. The paper is accepted to the AAAI-27 Main Technical Track, with proceedings publication forthcoming. To cite the preprint, use:

```bibtex
@misc{then2026displacement,
  title     = {Where Displacement Evidence Survives: Photon-Limited Alignment
               in Few-Bit Quanta Video Restoration},
  author    = {Then, Samuel Shi Jie and Shen, Li and Zhang, Feng and Shinozaki, Hirotaka},
  year      = {2026},
  eprint    = {2612.07646},
  archivePrefix = {arXiv},
  primaryClass = {eess.IV},
  url       = {https://arxiv.org/abs/2612.07646},
  note      = {Accepted to the AAAI-27 Main Technical Track; to appear},
}
```

## Acknowledgments

This work was conducted during the first author's internship at Pentas Vision Pte. Ltd., Singapore. The implementation builds on NAFNet and DCNv2, and includes a protocol-matched QUIVER baseline.
