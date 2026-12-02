# Supplementary utilities

Analysis, validation, visualization, and checkpoint smoke checks live here. The primary training and evaluation entry points remain at the repository root. Run the commands below **from the repository root** after installing `requirements.txt`.

Script paths changed from `python script.py` to `python misc/script.py`. Repository-relative checkpoint, configuration, cache, and output paths are preserved; generated results still go under the root `runs/` directory by default.

## Alignment diagnostics

These tools use clean-reference motion and intensity for offline analysis. They do not supply clean flow to restoration training or inference. See the [analysis guide](../docs/analysis.md) for definitions and cache details.

| Script | Purpose |
|---|---|
| [`plot_dalign_heatmap.py`](plot_dalign_heatmap.py) | Physical detectability map and percentile-clipped visualization |
| [`plot_offset_energy_vs_dalign.py`](plot_offset_energy_vs_dalign.py) | DCN offset-energy enrichment for a selected neighbor-to-center pair |
| [`compute_finite_b_controls.py`](compute_finite_b_controls.py) | Contrast, displacement, Poisson, and finite-B diagnostic controls |
| [`compute_finite_b_controls_multiwindow.py`](compute_finite_b_controls_multiwindow.py) | Controls across additional temporal windows |
| [`scene_motion_vs_alignment_gain.py`](scene_motion_vs_alignment_gain.py) | Scene-level association between observable motion and alignment gain |

```bash
python misc/plot_dalign_heatmap.py \
    --test-root /path/to/i2-2kfps_v1_png/test \
    --scene test_00008

python misc/plot_offset_energy_vs_dalign.py \
    --test-root /path/to/i2-2kfps_v1_png/test \
    --ckpt-dir checkpoints/table1_mono
```

The plotting CLI defaults to one frame pair; it is not the complete all-neighbor aggregation in the paper. Check each script's options before selecting windows or neighbors. `scene_motion_vs_alignment_gain.py` retains experiment-specific input constants for the test data and existing evaluation CSVs; adjust those paths before running it.

## Synthetic validation

The joint shift–gain and fixed-domain tools account for nuisance gain. Earlier scalar and known-profile experiments are retained as exploratory controls, rather than interchangeable reproductions of the final joint-estimation experiment. These scripts need no trained network or video dataset.

| Script | Purpose |
|---|---|
| [`spatial_shift_gain_joint_validation.py`](spatial_shift_gain_joint_validation.py) | Joint displacement and gain estimation |
| [`spatial_shift_fixed_domain_validation.py`](spatial_shift_fixed_domain_validation.py) | Joint estimation on a fixed parameter domain, including likelihood controls |
| [`spatial_shift_fixed_domain_checks.py`](spatial_shift_fixed_domain_checks.py) | Additional checks for the fixed-domain experiment |
| [`finite_b_aperture_geometry.py`](finite_b_aperture_geometry.py) | Analytic edge-versus-corner Fisher-matrix rank control |
| [`finite_b_spatial_displacement_validation.py`](finite_b_spatial_displacement_validation.py) | Known-profile spatial displacement experiment |
| [`finite_b_spatial_postprocess.py`](finite_b_spatial_postprocess.py) | Confidence intervals and summaries for that experiment |
| [`finite_b_displacement_validation.py`](finite_b_displacement_validation.py) | Earlier scalar plug-in displacement experiment |
| [`finite_b_displacement_validation_pooled.py`](finite_b_displacement_validation_pooled.py) | Pooled-measurement version of the scalar experiment |

```bash
python misc/spatial_shift_fixed_domain_validation.py --help
python misc/finite_b_aperture_geometry.py
```

## Checkpoint checks and visualizations

| Script | Purpose |
|---|---|
| [`smoke_test.py`](smoke_test.py) | Fast first-window check of released checkpoints |
| [`viz_offsets.py`](viz_offsets.py) | Reconstruction and offset visualization panels |

```bash
python misc/smoke_test.py \
    --device cuda:0 \
    --data_root /path/to/i2-2kfps_v1_png

python misc/viz_offsets.py \
    --test_root /path/to/i2-2kfps_v1_png/test \
    --device cuda:0
```

Smoke checks use fewer windows than the full evaluation. Use the root evaluation scripts and the [reproduction guide](../docs/reproducing.md) for paper metrics.
