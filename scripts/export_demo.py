"""Bundle the viewer as one portable HTML file. Uses only the standard library."""
import argparse
from html import escape
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]


def standalone(*, review=None):
    docs = ROOT / "docs"
    html = (docs / "index.html").read_text(encoding="utf8")
    for tag, name, link in [
        ("style", "studio.css", '<link rel="stylesheet" href="studio.css">'),
        *(( "script", name, f'<script src="{name}"></script>')
          for name in ("atlas.js", "replay.js", "render.js", "webgl.js", "agent.js", "studio.js")),
    ]:
        body = (docs / name).read_text(encoding="utf8")
        if html.count(link) != 1 or f"</{tag}" in body.lower():
            raise ValueError(f"Cannot embed {name} safely")
        html = html.replace(link, f"<{tag}>\n{body}\n</{tag}>")
    if re.search(r'<(?:link|script|img)\b[^>]*(?:href|src)=', html):
        raise ValueError("Viewer still requires external files")
    if review is not None:
        placeholder = '<template id="reviewData">null</template>'
        if html.count(placeholder) != 1:
            raise ValueError("Missing review data slot")
        payload = escape(json.dumps(review, allow_nan=False, separators=(",", ":")))
        html = html.replace(placeholder, f'<template id="reviewData">{payload}</template>')
    return html


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "outputs" / "ST-Volume.html")
    args = parser.parse_args()
    content = standalone()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf8", newline="\n") as stream:
        stream.write(content)
    print(args.out)
