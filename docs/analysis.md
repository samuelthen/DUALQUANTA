# Alignment Detectability Analysis

The full-burst entry points reproduce the paper's DCN-versus-detectability analysis over all ten temporal neighbors. Selected-pair plotting tools remain available for exploration and heatmap visualization.

Run commands from the repository root after installing `requirements.txt`. The i2-2kfps data and trained checkpoints are external inputs; the full-burst helpers load local weights without downloading them.

## Full-burst paper analysis

Each test-scene directory must contain at least 11 ordered PNG frames. The scripts use its first 11 frames, center frame 6, and all ten non-center neighbors. Defaults are 31 scenes, `PPP=3.25`, `B=7`, and 20,000 scene-bootstrap resamples.

Provide local monochrome checkpoints named `dcn_h2.pth`, `dcn_h4.pth`, `dcn_h8.pth`, and `dcn_h16.pth` under `--ckpt-dir`. The guided comparison also requires `spynet_dcn.pth`. The direct curves and H/8 controls require a torchvision RAFT-Large state dictionary through `--raft-ckpt`. The H/8 control script only needs `dcn_h8.pth` from the monochrome checkpoints.

**Direct DCN curves across four scales:**

```bash
python misc/plot_offset_energy_vs_dalign_full_burst.py \
  --test-root /path/to/i2-2kfps_v1_png/test \
  --ckpt-dir checkpoints/table1_mono \
  --raft-ckpt /path/to/raft_large.pth \
  --device cuda
```

Outputs go to `runs/offset_energy_dalign_full_burst/`: PNG/PDF curves, a per-pair CSV, aggregate NPZ statistics, and reusable diagnostic and offset-energy caches.

**SPyNet-guided versus direct H/2:** run this after the direct-scale command, using the same test root and output directory:

```bash
python misc/plot_spynet_guided_offset_vs_dalign_full_burst.py \
  --test-root /path/to/i2-2kfps_v1_png/test \
  --ckpt-dir checkpoints/table1_mono \
  --device cuda
```

This measures the final sampling offsets, including the SPyNet flow prior and learned DCN residual. It reuses the direct-scale diagnostic caches and writes guided curves, comparisons, and per-pair statistics under the same output directory.

**H/8 spatial controls and paired statistics:**

```bash
python misc/analyze_offset_controls_full_burst.py \
  --test-root /path/to/i2-2kfps_v1_png/test \
  --ckpt-dir checkpoints/table1_mono \
  --raft-ckpt /path/to/raft_large.pth \
  --device cuda
```

This writes `offset_controls_full_burst.json` and `offset_controls_full_burst.csv` under `runs/offset_controls_full_burst/`. Controls are gradient energy, relative contrast, geometry without the photon factor, full detectability, and a shuffled detectability map. The shuffled null permutes the pooled H/8 map. Map precision and default bootstrap seeds preserve the original analysis conventions.

All three commands accept `--max-scenes`, `--bootstrap-resamples`, and `--out-dir`. For a short run, use `--max-scenes 1 --bootstrap-resamples 200`; its intervals are only a smoke check. Use `--device cpu` on machines without CUDA. Reuse the same `--out-dir` for the direct-scale and guided commands, and use a fresh directory when changing input data or weights.

### Aggregation and coordinates

For each temporal pair, offset energy is normalized by its spatial mean and diagnostic values are grouped into within-pair deciles. Pair statistics are averaged within each scene before scenes are averaged or bootstrapped. The independent sampling units are the 31 scenes. Empty decile bins remain missing rather than being replaced by zero.

These commands reproduce the original neighbor-grid diagnostic convention: clean-input RAFT estimates neighbor-to-center flow, diagnostic maps are computed on the neighbor image, and mean-pooled values are compared with center-indexed DCN offset energy at corresponding array indices. No coordinate transport is applied. A coordinate-matched sensitivity analysis requires transporting the diagnostic to the center grid and applying the same validity mask to every control; it is a separate analysis from these reproduction commands.

The original H/8 reference values are mean Spearman correlation `0.48016962` and top-decile enrichment `2.82202213`. The full-minus-geometry top-decile increment is `0.12326017`. These are sampling-allocation statistics rather than optical-flow accuracy or causal reconstruction gains.

## Linear clipped heatmap

The paper visualization is a **linear** `inferno` map with display values clipped at the scene's 99th percentile:

```python
imshow(D_align, cmap="inferno", vmin=0, vmax=percentile(D_align, 99))
```

This clipping is display-only. The cached `D_align` values and all decile calculations use the unclipped physical map.

Run the default frame-1 to frame-6 analysis with:

```bash
python misc/plot_dalign_heatmap.py \
  --test-root /path/to/i2-2kfps_v1_png/test \
  --scene test_00008
```

The command writes the heatmap, a JSON summary, and a reusable compressed map cache under `runs/dalign_heatmaps/`. Add `--no-colorbar` for a clean image-only panel. Subsequent runs reuse the RAFT/map cache unless `--refresh` is supplied.

## Physical map

Stored RGB is linearized with gamma 2.2. The photon intensity for the reference frame is

```text
alpha     = 3.25 / mean_{all 11 frames, pixels}(R_linear + G_linear + B_linear)
lambda(x) = alpha * [R_linear(x) + G_linear(x) + B_linear(x)].
```

Frozen torchvision RAFT-large estimates clean-RGB motion from frame 1 to frame 6. With Sobel derivatives divided by 8,

```text
c(x)       = |grad lambda(x)| / [lambda(x) + epsilon]
d_n(x)     = [u(x) grad_x lambda(x) + v(x) grad_y lambda(x)]
             / [|grad lambda(x)| + epsilon]
kappa(x)   = lambda(x)^2 / {B [exp(lambda(x)/B) - 1]}
D_align(x) = [c(x) d_n(x)]^2 kappa(x).
```

The operating constants are `PPP=3.25`, `B=7`, burst length `T=11`, reference frame `1`, and target frame `6`.

## Selected-pair DCN deciles

The earlier `misc/plot_offset_energy_vs_dalign.py` script evaluates `dcn_h2`, `dcn_h4`, `dcn_h8`, and `dcn_h16` for one selected pair. At every alignment-grid location, its offset energy is

```text
E_offset(x) = mean over 8 deformable groups and 9 kernel points of (dx^2 + dy^2).
```

For the selected temporal pair, each scene is normalized by its mean offset energy. Full-resolution `D_align` is mean-pooled onto the corresponding DCN grid, then grouped using common decile boundaries for that scale. This exploratory script uses global deciles and mean-plus/minus-SEM shading; use the full-burst commands above for the paper's within-pair deciles and scene-bootstrap intervals.

```bash
python misc/plot_offset_energy_vs_dalign.py \
  --test-root /path/to/i2-2kfps_v1_png/test \
  --ckpt-dir checkpoints/table1_mono
```

All unclipped maps are cached under `runs/offset_energy_dalign/`; percentile clipping is never used for decile assignment.
