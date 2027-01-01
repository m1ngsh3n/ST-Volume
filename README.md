<h1 align="center">
  <a href="https://m1ngsh3n.github.io/ST-Volume/"><img src="docs/wordmark.svg" width="360" alt="ST-Volume"></a>
</h1>
<p align="center"><strong>3D reconstruction and deformation recovery for spatial transcriptomics</strong></p>
<p align="center">
  <a href="https://github.com/m1ngsh3n/ST-Volume/actions/workflows/tests.yml"><img src="https://github.com/m1ngsh3n/ST-Volume/actions/workflows/tests.yml/badge.svg?branch=main" height="19" alt="CPU tests on main"></a>
  <a href="#quick-start"><img src="https://img.shields.io/badge/Python-3.10-366C91.svg" height="19" alt="Tested with Python 3.10"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-557969.svg" height="19" alt="MIT license"></a>
</p>
<p align="center">
  <a href="https://m1ngsh3n.github.io/ST-Volume/"><strong>Atlas Studio</strong></a> ·
  <a href="https://m1ngsh3n.github.io/ST-Volume/#review"><strong>Agent Workbench</strong></a> ·
  <a href="https://m1ngsh3n.github.io/ST-Volume/#ask" title="Ask the atlas"><strong>Ask</strong></a>
</p>

<picture>
  <source media="(prefers-reduced-motion: reduce)" srcset="docs/atlas-poster.png">
  <img alt="Mouse hemisphere rotating in two synchronized views: regions transferred from measured sections and predicted Slc17a7 expression" src="docs/atlas.gif" width="100%">
</picture>

*MERFISH mouse brain, Animal 1.* Two views of the same reconstructed hemisphere. Left: transferred anatomical regions. Right: predicted *Slc17a7* expression above a display threshold. [High-resolution still](docs/atlas-poster.png) · [Data and rendering](docs/atlas.md)

<p align="center">
  <a href="#quick-start">Quick start</a> ·
  <a href="docs/reproduce.md">Reproduce</a> ·
  <a href="METHODS.md">Methods</a> ·
  <a href="#citation-and-license">Cite</a>
</p>

ST-Volume fits a geometric and molecular model to aligned spatial transcriptomics sections. Query a missing depth or specific XYZ locations. A separate coordinate-only screen proposes possible perturbations for review; recovery requires an explicit task.

## Browser demo

**[Launch the interactive demo](https://m1ngsh3n.github.io/ST-Volume/)** without installing Python or providing an API key. To work offline, open `docs/index.html` after downloading and extracting the repository. Keep the files in `docs/` together.

The atlas uses WebGL 2 when available and falls back to Canvas 2D. Dragging and rotating keep the same resolution and the same selected display bins as the still view.

| Workspace | A first experiment |
| --- | --- |
| [**Atlas Studio**](https://m1ngsh3n.github.io/ST-Volume/) | Drag to orbit, click a domain to isolate it, then select **Gene → Dual (A+B)**. Compare *Slc17a7* and *Gad2*, move the AP cutaway and click a bin for its coordinates and relative levels. |
| [**Agent Workbench**](https://m1ngsh3n.github.io/ST-Volume/#review) | Type **Screen the gap** → **Why?** → **Confirm preview** → **Swipe**. Drag across the gap. Type **Undo** or try **Screen control** to see an abstention. Chinese commands work too: **检查缺损 → 为什么 → 确认预览 → 撤销**. |
| [**Ask the atlas**](https://m1ngsh3n.github.io/ST-Volume/#ask) | Try **Compare Drd2 in striatum and hippocampus**. Select a result to focus the 3D view. Type **Show Pvalb and Gad2** to compare two channels. |

The browser uses local command rules, precomputed synthetic recovery examples and a binned MERFISH atlas. It calculates marker summaries locally. There is no live LLM call, data upload or fitting in the browser. [Screen your own CSV with Python](docs/agent.md) · [Display conventions](docs/atlas.md)

<details>
<summary>Atlas Studio · inspect anatomical domains</summary>

![Atlas Studio with the reconstructed hemisphere, domain selectors and camera controls](docs/studio-preview.png)

**Ask → Compare Drd2 in striatum and hippocampus.** The bars use the same marker scale for both domains. Select a result to move from comparison to anatomy.

![Domain comparison alongside the striatal Drd2 prediction in Atlas Studio](docs/atlas-chat.png)

</details>

<details>
<summary>Agent Workbench · synthetic gap completion</summary>

![A local conversation alongside the swipe comparison of input and preview](docs/agent-preview.png)

The gap example keeps all 346 observed sites fixed and adds 45 queries. The slider reveals two co-registered views. [Regenerate the examples](scripts/build_demo.py) with `python -m scripts.build_demo`.

</details>

**Share or host.** Run `python -m scripts.export_demo` at the repository root for a portable `outputs/ST-Volume.html` (Python 3.10, standard library only). The script refuses to overwrite an existing file; pass `--out path/to/new.html` for a new copy. For a static site, serve `docs/` as the web root. [Hosting and checks](docs/atlas.md#hosting-and-checks)

## Review your own stack

After [installing the Python dependencies](#quick-start), prepare 13 registered sections as a CSV with columns `section,x,y,z`. For a read-only, interactive report:

```sh
python -m scripts.screen_stack data/stack.csv --review-html outputs/review.html
```

Open `outputs/review.html` to inspect the primary sample in 3D or next to adjacent sections. The command prints the same screening JSON with or without the report. No automatic correction or server is involved. **Keep the report private:** it contains section labels, depths and sampled geometry. [Input requirements and interpretation](docs/agent.md#screen-your-own-stack)

## Reproduce a real section

![Flysta3D four measured sections and a reconstructed section with measured and predicted TwdlV expression](docs/flysta3d.png)

[The Flysta3D tutorial](docs/reproduce.md) uses one published H5AD file. Four support sections bracket E16–18 h S07. The workflow saves 1,104 predicted locations with 1,000 genes, verifies the saved artifacts, then loads held-out measurements for six spatial metrics. The plot above uses the supports and prediction only.

## Quick start

Clone the repository with Git:

```sh
git clone https://github.com/m1ngsh3n/ST-Volume.git
cd ST-Volume
```

Alternatively, [download the source ZIP](https://github.com/m1ngsh3n/ST-Volume/archive/refs/heads/main.zip), extract it and open a terminal in the folder containing `st_volume.py`.

From the repository root, create a new environment with **Python 3.10**. CPU tests run on Windows and Ubuntu.

**Windows PowerShell**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

If PowerShell blocks activation, use `.\.venv\Scripts\python.exe` in place of `python` for installation and the remaining commands.

**Linux / macOS**

```sh
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

**Reconstruct one synthetic section in two steps.** Use a fresh checkout or empty output directories. No external data are needed.

```sh
python scripts/reproduce_st_volume.py make-smoke --output-dir outputs/demo
python scripts/run_st_volume.py --config configs/reproduction/paper_v6.yaml --support-manifest outputs/demo/supports.json --query-z 1.5 --output-dir output
```

The first command creates four synthetic support sections and a separate evaluation fixture. The second reconstructs z = 1.5 and writes `output/query_000.npz` (24 locations, three synthetic genes) and `output/release_manifest.json`. Neither command evaluates a biological benchmark.

**Optional: run the two-depth recipe and score the locked predictions.** Reuse the same fixture; do not repeat `make-smoke`.

```sh
python scripts/reproduce_st_volume.py run --recipe outputs/demo/recipe.json
python scripts/reproduce_st_volume.py evaluate --prediction-lock outputs/demo/prediction/prediction_lock.json --evaluation-manifest outputs/demo/evaluation.json --output outputs/demo/metrics.json
```

The recipe reconstructs z = 0.5 and 1.5 in `outputs/demo/prediction/`. Prediction does not read evaluation targets. Evaluation verifies prediction hashes before loading the held-out arrays and uses nearest-site projection for **example diagnostics**, not the manuscript's full spatial benchmark.

```sh
python -m scripts.example_recovery
python -m pytest -q
```

The [recovery example](scripts/example_recovery.py) illustrates screening, boundary and strain recovery, and molecular queries at proposed gap sites. The tests run offline after dependency installation. Install `requirements-fly.txt` to include the optional Flysta3D adapter tests.

## Use your own sections

To work with an aligned stack, start from the generated `outputs/demo/supports.json` and replace its synthetic inputs and provenance. Use unique section IDs, finite distinct depths and one common registered coordinate frame. Each section points to an NPZ file relative to the manifest, with exactly these arrays:

| Array | Shape | Meaning |
| --- | --- | --- |
| `xy` | N × 2 | Finite aligned planar coordinates |
| `expression` | N × G | Finite nonnegative preprocessed values, same scale across sections |
| `latent` | N × P | Finite row-aligned features; an N × 1 zero array is sufficient for XY-only transport |
| `gene_names` | G | Unique strings, same ordering for every section |

Specify preprocessing and alignment explicitly. Do not place withheld sections, cell labels or masks in the support files. The software does not infer physical units; document the transforms used for XY and depth. Use a common gene panel, ordered rows and a consistent normalization library.

```python
from st_volume import STVolume, load_support_manifest

data = load_support_manifest("outputs/demo/supports.json")
model = STVolume().fit_manifest(data)
section = model.query(1.5)
print(section.xyz.shape, section.expression.shape)
values = model.query_points(section.xyz[:5]).expression
print(values.shape)
```

For provenance-tracked runs, adapt the generated recipe or invoke:

```sh
python scripts/run_st_volume.py --support-manifest outputs/demo/supports.json --config configs/reproduction/paper_v6.yaml --query-z 1.5 --output-dir outputs/custom
```

See [Methods and reproducibility](METHODS.md) for the numerical settings and input contracts. The [public API](st_volume.py) exposes `STVolume` for reconstruction, `CoordinateRecovery` for boundary and strain recovery, and `GapCompletion` for proposed gap locations. Use `complete_dropout_expression` for molecular predictions at those locations. New support manifests use `st_volume_support_manifest_v5`; earlier V5 manifests remain readable. The manifest version is distinct from the [V6 algorithm configuration](configs/reproduction/paper_v6.yaml).

## Repository scope

This is the numerical reference implementation with a lightweight local viewer. It does not redistribute the experimental matrices, external baseline implementations or the full Workbench server.

- [Algorithms and evaluation conventions](METHODS.md)
- [Agent roles, screening and prompts](docs/agent.md)
- [Browser data, source attribution and media regeneration](docs/atlas.md)
- [Flysta3D target definitions](configs/flysta3d/splits.json) · [Tests](tests)

For help, [open an issue](https://github.com/m1ngsh3n/ST-Volume/issues/new) with the command or browser steps, the expected result and the actual output. Use the synthetic examples whenever possible. Do not attach private data, section reports or credentials.

## Citation and license

Use [CITATION.cff](CITATION.cff) to cite the software. The original ST-Volume code is released under the [MIT License](LICENSE). Third-party datasets and dependencies retain their own terms. Please cite the source studies for the [MERFISH display data](docs/atlas.md#data-provenance) and [Flysta3D examples](docs/reproduce.md) when using them.
