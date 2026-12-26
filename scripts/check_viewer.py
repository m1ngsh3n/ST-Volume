"""Optional UI checks, independent of Python model dependencies.

Run with: python -m scripts.check_viewer [--channel msedge]
"""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

from playwright.sync_api import sync_playwright

from scripts.export_demo import ROOT, standalone


def check_motion(page):
    canvas = page.locator("#brain")
    size = "() => [document.querySelector('#brain').width, document.querySelector('#brain').height]"
    initial = page.evaluate(size)
    bounds = canvas.bounding_box()
    assert initial[0] >= bounds["width"]
    x = bounds["x"] + bounds["width"] / 2
    y = bounds["y"] + bounds["height"] / 2
    page.mouse.move(x, y)
    page.wait_for_selector("#readout")
    page.mouse.click(x, y)
    page.wait_for_selector("#pin")
    page.click("#clearPin")
    yaw = page.evaluate("scene.yaw")
    page.mouse.move(x, y)
    page.mouse.down()
    page.mouse.move(x + 55, y + 15, steps=3)
    page.wait_for_function("start => scene.yaw !== start && !raf", arg=yaw)
    assert page.evaluate(size) == initial
    page.mouse.up()
    page.mouse.wheel(0, -100)
    page.wait_for_function("scene.zoom > 1 && !raf")
    assert page.evaluate(size) == initial
    page.click("#turn")
    yaw = page.evaluate("scene.yaw")
    page.wait_for_function("start => scene.yaw !== start", arg=yaw)
    assert page.evaluate(size) == initial
    page.click("#turn")
    page.click("[data-reset]")
    print("Atlas:", canvas.get_attribute("data-renderer"), initial)


def check(page, url):
    errors = []
    requests = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.on("request", lambda r: requests.append(r.url))
    page.set_default_timeout(5000)
    page.goto(url)
    page.wait_for_function("document.querySelector('#brain').width > 400")
    check_motion(page)
    page.click("#geneTab")
    page.click("#dual")
    page.click("#genesB button:nth-child(3)")
    assert page.evaluate("activeMarkers()") == "Slc17a7 + Drd2"
    page.click("#single")
    page.click("#structureTab")
    page.click("#depth")
    assert page.is_visible("#depthKey")
    page.click("[data-reset]")
    page.click("#reviewTab")

    def ask(text, expected_phase):
        page.fill("#message", text)
        page.press("#message", "Enter")
        assert page.evaluate("phase") == expected_phase, text

    ask("Confirm preview", 0)
    ask("Screen control", 1)
    ask("Confirm preview", 1)
    assert page.is_hidden("[data-view=compare]")
    ask("检查缺损", 1)
    ask("Show neighbors", 1)
    assert page.evaluate("view") == "neighbors"
    ask("为什么", 1)
    assert "346" in page.inner_text("#thread")
    ask("Show S09", 1)
    ask("Confirm preview", 1)
    ask("Show S07", 1)
    ask("Do not confirm", 1)
    ask("确认预览", 2)
    assert "45" in page.inner_text("#thread")
    assert page.is_visible("[data-view=compare]")
    ask("Swipe", 2)
    assert page.is_visible("#divider")
    ask("撤销", 1)
    assert page.is_hidden("#divider")
    ask("Screen strain", 1)
    page.click("#action")
    assert page.evaluate("view") == "compare"
    page.click("#action")
    assert page.evaluate("phase") == 1
    ask("Where is Drd2 high?", 1)
    assert "Striatum" in page.locator(".message").last.inner_text()
    page.locator(".message").last.locator("button").first.click()
    page.wait_for_selector("#atlasPane")
    assert page.evaluate("atlas.regions[scene.region]") == "Striatum"
    assert page.evaluate("activeMarkers()") == "Drd2"
    page.click("#reviewTab")
    ask("Show Pvalb and Gad2", 1)
    page.wait_for_selector("#atlasPane")
    assert page.evaluate("activeMarkers()") == "Pvalb + Gad2"
    page.click("#reviewTab")
    ask("<img src=bad>", 1)
    page.click("#atlasTab")
    page.click("#askAtlas")
    page.wait_for_selector("#atlasPane #message")
    ask("比较纹状体和海马体的 Drd2", 1)
    rows = page.locator("#thread .domain-result")
    assert rows.count() == 2
    assert "Striatum" in rows.first.inner_text()
    rows.last.click()
    assert page.evaluate("atlas.regions[scene.region]") == "Hippocampus"
    ask("显示下丘脑里的 Slc17a7 和 Gad2", 1)
    assert page.evaluate("activeMarkers()") == "Slc17a7 + Gad2"
    assert page.evaluate("atlas.regions[scene.region]") == "Hypothalamus"
    page.click("#toControls")
    page.wait_for_selector("#atlasControls")
    page.click("#reviewTab")
    page.wait_for_selector("#reviewPane #message")
    assert "<img src=bad>" in page.inner_text("#thread")
    assert "比较纹状体" not in page.inner_text("#thread")
    assert not page.locator("#thread img").count()
    page.click("#reset")
    for width, height in ((1366, 768), (390, 844), (360, 740)):
        page.set_viewport_size({"width": width, "height": height})
        assert page.evaluate("document.body.scrollWidth <= innerWidth")
        assert page.locator("#prompt").bounding_box()["width"] >= 250
    assert not errors, errors
    assert all(r.startswith("file:") for r in requests), requests


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--channel", help="Optional installed Chromium channel, e.g. msedge")
    args = parser.parse_args()
    with TemporaryDirectory() as tmp, sync_playwright() as pw:
        bundle = Path(tmp) / "ST-Volume.html"
        bundle.write_text(standalone(), encoding="utf8")
        browser = pw.chromium.launch(channel=args.channel)
        for path, fallback in ((ROOT / "docs" / "index.html", False), (bundle, False), (bundle, True)):
            page = browser.new_page(offline=True)
            if fallback:
                page.add_init_script("""const originalContext = HTMLCanvasElement.prototype.getContext;
                    HTMLCanvasElement.prototype.getContext = function(type, ...args) {
                        return type === 'webgl2' ? null : originalContext.call(this, type, ...args);
                    };""")
            check(page, path.as_uri())
            if fallback:
                assert page.get_attribute("#brain", "data-renderer") == "canvas2d"
            page.close()
            print(f"{path.name}: OK")
        browser.close()
