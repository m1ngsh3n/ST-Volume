"""Optional maintainer task: encode the local demo's numerical renderings for GitHub."""
import argparse
import base64
import io
from pathlib import Path

from PIL import Image
from playwright.sync_api import sync_playwright

DOCS = Path(__file__).resolve().parents[1] / "docs"
FRAME = """([t,scale])=>{
  const canvas=document.createElement("canvas");
  canvas.width=896*scale;canvas.height=324*scale;
  const ctx=canvas.getContext("2d");
  ctx.scale(scale,scale);
  ctx.fillStyle="#0b1521";ctx.fillRect(0,0,896,324);
  const f=2*Math.PI*t;
  const camera={...defaults(),yaw:2.94+.65*Math.sin(f-.44),
    pitch:.14+.31*Math.sin(f+.05),zoom:.965};
  for(const i of [0,1]){
    const x=448*i, c=document.createElement("canvas");
    c.width=432*scale*2;c.height=254*scale*2;
    const opts=i?{...camera,gene:0,threshold:80}:camera;
    brain.render(c.getContext("2d"),c.width,c.height,opts);
    ctx.imageSmoothingQuality="high";ctx.drawImage(c,x+8,49,432,254);
    label(ctx,i?"Predicted expression":"Anatomical regions",x+25,32,17,"#e7eff9","left");
    if(i){
      ctx.fillStyle="#77e7d0";ctx.font="italic 20px Georgia,serif";
      ctx.textAlign="right";ctx.fillText("Slc17a7",x+424,32)
    }else{
      label(ctx,"MERFISH",x+424,32,13,"#77e7d0","right")
    }
  }
  ctx.fillStyle="#2a3e4e";ctx.fillRect(448,24,1,276);
  return canvas.toDataURL().split(",")[1]
}"""


def output(page, t, scale):
    data = base64.b64decode(page.evaluate(FRAME, [t, scale]))
    return Image.open(io.BytesIO(data)).convert("RGB")


def capture(page, frames):
    output(page, 0, 2).save(DOCS / "atlas-poster.png")
    if frames == 0:
        return
    images = [output(page, k/frames, 1) for k in range(frames)]
    palette = images[0].quantize(colors=192, method=Image.Quantize.MEDIANCUT)
    indexed = [img.quantize(palette=palette, dither=Image.Dither.NONE) for img in images]
    indexed[0].save(DOCS / "atlas.gif", save_all=True, append_images=indexed[1:],
                    duration=90, loop=0, optimize=False, disposal=1)


def review(page):
    page.emulate_media(reduced_motion="reduce")
    page.set_viewport_size({"width": 1460, "height": 980})
    page.wait_for_function("document.querySelector('#brain').width > 400")
    page.evaluate("() => draw()")
    page.screenshot(path=DOCS / "studio-preview.png", full_page=True)
    page.click("#askAtlas")
    page.fill("#message", "Compare Drd2 in striatum and hippocampus")
    page.press("#message", "Enter")
    page.locator(".domain-result").first.click()
    page.mouse.move(3, 3)
    page.evaluate("() => draw()")
    page.screenshot(path=DOCS / "atlas-chat.png", full_page=True)
    page.click("#reviewTab")
    page.click("[data-case=gap]")
    for text in ("Screen the gap", "Confirm preview"):
        page.fill("#message", text)
        page.press("#message", "Enter")
    page.click("[data-view=wipe]")
    page.wait_for_selector('[data-view=wipe][aria-pressed="true"]')
    page.mouse.move(3, 3)
    page.wait_for_function("document.querySelector('#canvas').width > 400")
    page.evaluate("() => draw()")
    page.screenshot(path=DOCS / "agent-preview.png", full_page=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--channel", help="Optional installed Chromium channel, e.g. msedge")
    parser.add_argument("--ui-only", action="store_true", help="Refresh the two interface screenshots only")
    parser.add_argument("--frames", type=int, default=44)
    args = parser.parse_args()
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel=args.channel)
        page = browser.new_page(offline=True)
        page.goto((DOCS / "index.html").as_uri())
        if not args.ui_only:
            capture(page, args.frames)
        review(page)
        browser.close()
