# Interactive atlas · data and display

[Home](../README.md) · [Numerical methods](../METHODS.md) · [Agent Workbench](agent.md)

## Explore without installing Python

Open [Atlas Studio](https://m1ngsh3n.github.io/ST-Volume/), [Ask the atlas](https://m1ngsh3n.github.io/ST-Volume/#ask) or [Agent Workbench](https://m1ngsh3n.github.io/ST-Volume/#review) directly in your browser.

For offline use, download and extract this repository, then open `docs/index.html`. Keep the SVG, CSS and JS files beside it. The app works from disk and does not call a model or upload files.

- **Atlas.** Drag or use arrow keys to orbit. The wheel and ± buttons control magnification. Select a region to fit that region to the view. Hover over a visible glyph to inspect a display bin, not an individual measured cell. Click a bin to pin its AP, ML and DV coordinates and all four relative marker levels. R resets the camera. Reset all also clears the selection and filters.
- **Ask.** Open the conversation beside the volume. Try `Compare Drd2 in striatum and hippocampus` or `Show Gad2 in cerebellum`. Each result bar shows a mean on the full 0–100% marker scale. Click the region to inspect it and use **Controls** to adjust the view. Atlas and Workbench conversations are separate.
- **Cutaway.** The slider hides bins beyond an anterior–posterior (AP) coordinate. Explode separates six display blocks along AP; it does not add sections. The scale bar is hidden while the blocks are separated.
- **Expression.** The threshold is a fraction of each gene's own display scale, not a statistical cutoff. At 0% all bins are shown, including bins with zero predicted expression.
- **Dual (A+B).** Amber and teal are independent channels. A bin is visible when either channel passes the threshold. Bright overlap describes co-occurrence in a display bin, not co-expression within a cell.
- **Domain rankings.** For each marker, average the stored levels divided by 255 over all bins assigned to each named domain, including zeros. The top three exclude unassigned bins. The same display statistics are used in chat and the Gene sidebar, before thresholding or clipping.
- **Structure.** Relief uses a neutral material; AP depth colors the positions along the anterior–posterior axis. Point size changes the rendering only.
- **Agent Workbench.** Local synthetic examples use a separate 13-section stack. Candidate nomination and reversible preview are separate actions. Synthetic distances are in grid units and are unrelated to the atlas scale.

## Data provenance

Source: [A molecularly defined and spatially resolved cell atlas of the whole mouse brain](https://cellxgene.cziscience.com/collections/0cca8620-8dee-45d0-aef5-23f032a5cf09), MERFISH Animal 1, CELLxGENE dataset `90cdd3f7-e61e-43ed-97e9-ddc0f7e87827`. Please cite the source study when using its data.

This is a **display derivative**, not a downloadable expression dataset. The underlying reconstruction used 129 measured sections and local bracketing windows to generate 300 virtual sections. From the previously computed overview we use only 800 predicted sites per virtual plane, or 240,000 in total. Measurements, raw counts, row identifiers and complete expression matrices are not in the viewer. Region labels come from neighboring measured annotations, not a learned cell-type classifier.

[The packer](../scripts/build_atlas.py) takes the original Studio overview, which is not required to view the supplied example. It checks source files, excludes measured rows, then:

1. Groups points in 120 µm cubes in the CCF frame (DV, ML, AP). Each occupied cube contributes one glyph, positioned at its mean coordinate rounded to the nearest 50 µm.
2. Uses the most frequent transferred region per bin, including unassigned votes. Ties follow the stored region order. Of 109,937 bins, 2,779 are unassigned.
3. Averages each marker's predicted log1p(CP10k) values in each bin. Zero stays zero. Positive averages use display levels 1–255 capped at the positive 99.5th percentile of that gene's bin means. Do not compare colors between genes as absolute abundances.

[The renderer](render.js) uses an orthographic projection, shaded spheres and depth-based relief. Radius is visual, not a cell diameter. [WebGL 2](webgl.js) draws the atlas when available. A Canvas 2D fallback uses the same projected spheres if WebGL is unavailable or its context is lost. Both keep the same resolution and all selected bins during rotation, dragging, zoom and capture. Resolution depends on the viewport and pixel budget. On slower devices the frame rate may be lower. Bin counts describe the selection before occlusion, not a count of cells.

## Hosting and checks

For a local HTTP preview, run `python -m http.server 8000 --bind 127.0.0.1 --directory docs` from the repository root. Open <http://127.0.0.1:8000/>. Stop with Ctrl+C.

For GitHub Pages, use the repository’s `docs/` directory as the site source. No build service or API token is required by the app. The minimum static files are `index.html`, `wordmark.svg`, `studio.css`, `atlas.js`, `replay.js`, `render.js`, `webgl.js`, `agent.js` and `studio.js`. Deploy them together. Use the site root followed by `#review` for a direct link to the conversation.

For a portable copy, run `python -m scripts.export_demo` and share the resulting `outputs/ST-Volume.html`. The generated file is deliberately excluded from Git. With the optional Playwright setup below, `python -m scripts.check_viewer` checks the site files and a fresh single-file export with network access disabled.

## Regenerate the README media

With Python 3.10, Pillow and Playwright, run the following from the repository root. This optional maintainer workflow uses the supplied display pack. It does not rerun biological reconstruction.

```sh
python -m pip install Pillow playwright
python -m playwright install chromium
python -m scripts.preview_browser
```

Use `--channel msedge` instead of installing Chromium if Edge is already installed. The synchronized movie and poster use the same camera for the region map and *Slc17a7* (display levels ≥ 80/255). All three interface screenshots are captured from the working page. Use `--ui-only` to refresh just those images. The [Flysta3D example](reproduce.md) has its own data and plotting procedure.

Figure labels use Times New Roman when installed, with a local serif fallback. The viewer does not download fonts. To match the README images, render on a system with Times New Roman installed.
