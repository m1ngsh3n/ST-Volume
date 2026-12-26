# Reconstruct a held-out Flysta3D section

[Home](../README.md) · [Scoring protocol](../METHODS.md#evaluation)

This example predicts one section from four measured neighbors, then evaluates the prediction against the withheld measurements. It uses one file, not the complete developmental series.

## 1. Prepare one published file

Obtain **E16-18h_a_count_normal_stereoseq.h5ad** from the [Flysta3D resource](https://db.cngb.org/stomics/flysta3d/resource/) ([CNGBdb STDS0000060](https://db.cngb.org/stomics/datasets/STDS0000060/summary); [original publication](https://doi.org/10.1016/j.devcel.2022.04.006)). Follow the source terms and cite the dataset. Put the original file under `data/` or adjust `--source`. Do not re-save the H5AD. The expected SHA-256 is:

```text
d874eedbfd19e98d465b63f3ca9a1037622be53aeb0c168c8dabb4e2d5f7b031
```

Run from the repository root in an activated Python 3.10 environment. Install the additional dependencies and use a new output folder. This CPU example uses dense pairwise transport. The Flysta3D routine stops if available memory falls below 4 GiB or process resident memory exceeds 6 GiB at a resource check. It never substitutes a smaller sample to get around the check.

```sh
python -m pip install -r requirements-fly.txt
python -m scripts.flysta3d predict --source data/E16-18h_a_count_normal_stereoseq.h5ad --target E16-18h_a_S07 --out outputs/s07
```

## 2. Inspect the prediction before scoring

```sh
python -m scripts.plot_flysta3d --out outputs/s07 --image outputs/s07/overview.png
```

![Reconstructed fly section and TwdlV expression in measured neighbors](flysta3d.png)

The plot uses only the four supports and the prediction. The shared color limit for *TwdlV* is the 95th percentile of strictly positive support values. This display limit is not used to clip the score inputs.

- `prediction.npz`: normalized XY, expression, ordered gene names and query depth. To invert XY, multiply by `frame.scale` then add `frame.center` from `lock.json`.
- `support_0.npz` through `support_3.npz`: support coordinates, selected expression and original row indices.
- `lock.json`: section IDs, depths, input and artifact checksums, gene library and configuration fingerprints. Keep these files together.

## 3. Score independently

```sh
python -m scripts.flysta3d score --source data/E16-18h_a_count_normal_stereoseq.h5ad --target E16-18h_a_S07 --out outputs/s07
```

The scorer verifies the saved artifacts before reading S07 measurements. It writes `scores.json`. If a score file already exists, preserve it and start a new run in a different folder.

**Reference check for this section only** (not a cohort mean): 4,501 support sites → 1,104 predictions at 1,000 genes; 1,096 measured target sites. Of 1,237 measured anchors, 98.95% have native prediction coverage.

| Metric | Expected |
| --- | ---: |
| Location-wise Spearman | 0.722768 |
| Normalized L1 | 0.225767 |
| Mean gene PCC | 0.256379 |
| Pooled PCC | 0.886716 |
| Scaled MAE | 0.088911 |
| Top-20% Jaccard | 0.217594 |

Check section names, support counts and gene order before comparing floating-point values across numerical libraries or platforms.

## What enters the fit?

[The script](../scripts/flysta3d.py) hashes the source file for integrity and reads the section and gene axes. It decodes published section names, not internal categorical codes. During prediction it selects coordinate and count rows from **S05, S06, S08 and S09 only**. The target depth comes from the [split manifest](../configs/flysta3d/splits.json).

1. Use up to 2,000 sites per support, selected reproducibly from the source hash and section name. Keep the order of retained rows.
2. On the [11,703-gene common axis](../configs/flysta3d/common_genes.txt), normalize raw counts to 10,000 per site and apply log1p. Select 1,000 genes by pooled support variance and compute 24 principal components.
3. Center XY by the pooled support median and divide by the 90th percentile radius. Keep the published spatial depth. Use the [Flysta3D geometry discretization](../src/field/fly_joint.py) and the study-specific molecular readout (24 neighbors at fit, 6 at query, radius factor 1.2).
4. Evaluate on the full target, in the support-defined frame and gene order. Missing prediction coverage does not remove measured anchors.

The manifest contains 80 target definitions across five stages. To run another, change the source, exact published ID and output folder together. The figure command is specific to S07. The example above does not require the other four files.
