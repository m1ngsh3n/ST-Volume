"""Render the README figure from the S07 prediction; no clean target is used."""
import argparse
import json
from pathlib import Path

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from matplotlib.font_manager import FontProperties
from matplotlib.lines import Line2D

from src.release.io import sha256

BG, INK, MUTED, CYAN, GOLD = "#091628", "#f2f5fa", "#aabed4", "#73dacd", "#ffc477"


def draw(folder, destination, dpi=180):
    lock = json.loads((folder / "lock.json").read_text(encoding="utf8"))
    if lock["target"] != "E16-18h_a_S07":
        raise ValueError("The example graphic is for E16-18h_a_S07 only")
    data = []
    for name in ["support_0", "support_1", "prediction", "support_2", "support_3"]:
        path = folder / (name + ".npz")
        if sha256(path) != lock["files"][path.name]:
            raise ValueError(f"Changed prediction file: {path.name}")
        with np.load(path, allow_pickle=False) as record:
            data.append((record["xy"], record["expression"]))
            if name == "prediction":
                j = record["gene_names"].tolist().index("TwdlV")
    values = np.concatenate([x[:, j] for i, (_, x) in enumerate(data) if i != 2])
    vmax = float(np.quantile(values[values > 0], .95))
    fig = Figure(figsize=(14, 4.3), facecolor=BG, dpi=dpi)
    FigureCanvasAgg(fig)
    family = FontProperties(family=["Times New Roman", "Liberation Serif", "DejaVu Serif"]).get_name()

    def text(x, y, value, size=12, color=INK, weight="normal", align="left", style="normal"):
        fig.text(x, y, value, color=color, fontsize=size + 1, weight=weight, fontstyle=style,
                 ha=align, va="center", fontfamily=family)

    def line(x, y, c):
        fig.add_artist(Line2D(x, y, transform=fig.transFigure, color=c, lw=.8))

    text(.032, .895, "Flysta3D", 18, INK, "bold")
    text(.294, .892, "E16–18 h", 12, MUTED, align="right")
    line([.327, .327], [.106, .903], "#314258")
    stack = fig.add_axes([.012, .151, .30, .651])
    stack.set_axis_off()
    stack.set_aspect("equal")
    for i, (xy, _) in enumerate(data):
        # Orthographic projection with expanded depth for visual separation.
        u = .84 * xy[:, 0] - .543 * xy[:, 1]
        v = .279 * (.543 * xy[:, 0] + .84 * xy[:, 1]) + .387 * (i - 2)
        stack.scatter(u, v, s=5 if i == 2 else 3.4, linewidth=0,
                      color=GOLD if i == 2 else "#91bada", alpha=.99 if i == 2 else .7)
    stack.set_xlim(-1.35, 1.35)
    stack.set_ylim(-1.09, 1.09)
    text(.16, .092, "4 supports  +  1 virtual section", 11, MUTED, align="center")

    text(.354, .894, "TwdlV", 19, CYAN, "bold", style="italic")
    text(.446, .894, "Spatial expression", 16)
    text(.966, .894, "Native coordinates", 11, MUTED, align="right")
    cmap = LinearSegmentedColormap.from_list(
        "expression", ["#2f435e", "#376582", "#39aca7", "#a7dec2", "#ffdc83", "#fc9659"])
    for i, cx in enumerate((.446, .66, .874), start=1):
        xy, x = data[i]
        ax = fig.add_axes([cx - .102, .308, .204, .437])
        ax.set_axis_off()
        ax.set_aspect("equal")
        ax.set_xlim(-1.24, 1.24)
        ax.set_ylim(-.72, .72)
        ax.scatter(*xy.T, c=x[:, j], s=10, linewidth=0, cmap=cmap, vmin=0, vmax=vmax)
        label = ["S06   Measured", "S07   Predicted", "S08   Measured"][i-1]
        text(cx, .262, label, 12, GOLD if i == 2 else INK, "bold", "center")
    text(.354, .092, "log(1 + CP10k)", 10.5, MUTED)
    text(.509, .092, "0", 10.5, MUTED, align="right")
    bar = fig.add_axes([.52, .082, .184, .020])
    bar.imshow(np.linspace(0, 1, 256)[None], aspect="auto", cmap=cmap)
    bar.set_axis_off()
    text(.715, .092, f"{vmax:.2f}", 10.5, MUTED)
    text(.966, .092, "Support q95 cap", 10.5, MUTED, align="right")
    destination.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destination, dpi=dpi, facecolor=BG, metadata={"Software": "ST-Volume"})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="Directory containing lock.json")
    parser.add_argument("--image", type=Path, required=True)
    args = parser.parse_args()
    draw(args.out, args.image)
