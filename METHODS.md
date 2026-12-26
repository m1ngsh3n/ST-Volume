# ST-Volume · implementation guide

## Reconstruction

All public calls are available through [st_volume.py](st_volume.py). The command-line runner takes prepared, prealigned supports. Optional upstream alignment utilities are in [src/align/core.py](src/align/core.py); they are not invoked by the fit. Depth is a model coordinate, not a slice thickness. Keep the transformation from source units to the common model frame with each experiment.

| Operation | Implementation and contract |
| --- | --- |
| Input and settings | [Manifest](src/release/io.py), [configuration](configs/reproduction/paper_v6.yaml) and [fit](src/release/unified.py). At least two distinct measured depths. |
| Geometry | [Balanced transport](src/transport/balanced.py) on squared XY distances, [bidirectional paths](src/field/bidirectional_geometry.py) and [mass discretization](src/field/support_mass_discretization.py). [Support residual refinement](src/field/support_residual.py) requires at least four supports; with two or three the correction is zero. |
| Molecular field | [Gene-wise fusion](src/canonical/ot_local_reader.py) combines transport with up to eight inverse-distance XY neighbors pooled across the fitted supports. Coefficients are calibrated by support omission. [Pointwise field](src/field/pointwise_molecular.py): compact Wendland kernel with depth scale 0.35 in model units, 24 neighbors, radius factor 1.5 by default. |
| Queries | `model.query(z)` reconstructs an in-range section; `model.query_points(xyz)` evaluates specified locations. [Dense region queries](src/release/dense_query.py) take an explicitly defined query region. |
| Terminal extension | [predict_terminal_shape](src/release/terminal_shape.py) is separate from interpolation. Supply centered sections and a depth at most one adjacent interval outside the stack. The nearest two or three supports determine the continuation. |

The [recipe runner](src/release/recipe.py) uses `default` for the explicit YAML settings (transport regularization 0.02). The optional `brain_relative_0p005` and `brain_relative_0p02` profiles use the named factor times the median of the adjacent-pair medians of positive squared XY distances. These paths limit exact scale calculation to 9,000,000 entries per adjacent pair and use a narrower query kernel (6 neighbors, factor 1.2). The runner records the numerical settings it actually used. Do not silently subsample large inputs.

## Screening and recovery

These are separate calls. Only the screening classifier has stored fitted coefficients. The reconstruction model is fitted afresh on the provided sections.

- [Screen](src/screen.py): `screen_sections(xy, depths)` takes 13 aligned sections with 10–480 observed XY pairs each, in increasing depth order. It applies the [full and local classifier parameters](configs/screen.json). The returned slot is one-based. The highest score must exceed the full-window cutoff and the winning section and class must agree in the six-section windows. An optional matched higher-density view can veto the nomination. If status is `abstained`, the highest-scoring candidate is diagnostic only. No language model or expression matrix participates.
- [Coordinate recovery](src/recovery/coordinate.py): supply four or more distinct measured references in a shared frame. Declare `boundary` (outward or inward inferred) or `global_strain`. Pass a separate dictionary of observed suspect coordinates and matching depths strictly inside the reference range. For a consecutive block pass all its sections in one prediction call. Check the returned action; abstention is a valid result.
- [Single-section hippocampal boundary protocol](src/recovery/hippocampus.py): `recover_single_boundary(refs, section_id, xy, z)` takes inputs centered on the pooled reference median and divided by the 90th percentile reference radius. It preserves the primary action; a fallback uses reference residuals, consistency checks and displacement limits. Invert the normalization when reporting source coordinates.
- [Gap completion](src/recovery/dropout.py): fit on exactly three measured references bracketing the suspect depth. Keep the seed namespace fixed. Predict from at least 20 remaining observed sites without a missing-region mask. Observations and proposed queries remain distinct. No queries is a valid result.
- [Expression at gap sites](src/release/dropout.py): fit the molecular model on at least three bracketing references plus the remaining observations, never hidden rows. Give the identical partial section and proposed XY in the same model frame to `complete_dropout_expression`. Report new rows as predictions, not measured cells.

The [executable example](scripts/example_recovery.py) supplies the task explicitly, independently of the screen. It uses no real samples. For a held-out experiment preserve the split, site order, IDs, gene panel, units, normalization, reference list, random seeds and evaluation frame. Keep any hidden target separate from the fit.

## Evaluation

Use [the evaluation functions](src/evaluation.py) only after the prediction is fixed. The [Flysta3D tutorial](docs/reproduce.md) runs the complete six-metric scoring path. The small synthetic CLI demonstration instead uses nearest-site diagnostics.

- **Coordinate recovery:** `coordinate_errors(prediction_xy, truth_xy, h, frame=...)` takes corresponding rows. For optical cSCC use `"shared"` (no fit). For hippocampus and Flysta3D use `"kabsch"`: least-squares translation and rotation, determinant +1, no scaling or reflection. Both symmetric mean nearest-neighbor distance and pointwise RMSE use the same transformed points and spacing h.
- **Controlled gaps:** `gap_coverage(output_xy, removed_xy, h, protocol=...)` counts removed sites reached by any output site in the supplied frame. Thresholds: at most h for `cscc` and `hippocampus`, strictly below 0.5h for `flysta3d`. This measures geometric coverage, not expression recovery.
- **Molecular reconstruction:** `molecular_scores(supports, genes, truth_xy, truth_expression, prediction_xy, prediction_expression)` requires one frame, one ordered gene axis and matched expression scales. Site counts can differ.

For molecular scoring let ℓ be the median of the support sections' median nearest-neighbor spacings. Form a grid on the pooled support 0.5–99.5% XY extent padded by 1.5ℓ per side. Retain anchors within 2.5ℓ of a support site. Aggregate measured and predicted values separately with a Gaussian of width σ = 1.1ℓ truncated at 2ℓ. Score all anchors with measured coverage (at least 30); a missing prediction contributes zero. Report native prediction coverage separately.

The location-wise scores are the median Spearman correlation across anchors and the mean L1 discrepancy divided per anchor by the sum of both L1 norms plus 1e−8. Gene-wise PCC averages over variable target genes; pooled PCC uses the flattened arrays. Undefined constant-vector correlations contribute zero. Scaled MAE uses positive support 95th percentiles. The Jaccard sets use up to ceil(0.2 × anchor count) strictly positive locations per gene, with common coordinate-based tie breaking. Constant fields select no locations and an empty union scores zero. Both scaled MAE and Jaccard exclude genes without positive support values.
