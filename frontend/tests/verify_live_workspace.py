"""Exercise Warehouse filters and live Model/Dataset navigation against a running Studio."""

from __future__ import annotations

import argparse
import json
import re
from time import monotonic

from playwright.sync_api import Page, expect, sync_playwright

DRAW_COUNTER = """
localStorage.setItem('dronelab_guide_seen_v2', '1')
window.droneLabDrawCounts = new WeakMap()
for (const context of [window.WebGLRenderingContext, window.WebGL2RenderingContext]) {
  if (!context) continue
  for (const method of ['drawArrays', 'drawElements', 'drawArraysInstanced', 'drawElementsInstanced']) {
    const draw = context.prototype[method]
    if (!draw) continue
    context.prototype[method] = function (...args) {
      const counts = window.droneLabDrawCounts
      counts.set(this.canvas, (counts.get(this.canvas) || 0) + 1)
      return draw.apply(this, args)
    }
  }
}
"""


def exercise(page: Page, app_url: str) -> None:
    page.add_init_script(DRAW_COUNTER)
    frames = []

    def record(payload: str | bytes) -> None:
        frame = json.loads(payload)
        if frame.get("type") == "sim_frame" and frame.get("mode") == "training":
            frames.append((frame["step"], frame["state"]["position"]))

    page.on("websocket", lambda ws: ws.on("framereceived", record) if "/ws/sim" in ws.url else None)
    page.goto(app_url, wait_until="domcontentloaded")
    dismiss = page.get_by_role("button", name=re.compile("Dismiss"))
    if dismiss.count():
        dismiss.first.click()
    nav = page.locator("header")
    nav.get_by_text("Device", exact=True).click()
    page.get_by_role("button", name="Marine", exact=True).click()
    page.get_by_label("Motors / thrusters").select_option("2")
    expect(page.get_by_role("button", name=re.compile("Load .*BlueBoat", re.I)).first).to_be_visible()
    page.get_by_role("button", name="Land", exact=True).click()
    expect(page.get_by_role("button", name=re.compile("Load .*BlueBoat", re.I))).to_have_count(0)
    page.get_by_role("button", name="Clear filters").click()
    page.get_by_role("searchbox", name="Search designs").fill("X500")
    expect(page.get_by_role("button", name=re.compile("Load .*X500", re.I)).first).to_be_visible()

    nav.get_by_text("World", exact=True).click()
    expect(page.get_by_text("Synthetic Test Arenas", exact=True)).to_have_count(0)
    nav.get_by_text("Model", exact=True).click()
    canvas = page.locator("main > section canvas").first
    expect(canvas).to_be_visible()
    page.get_by_role("button", name="Start Online RL", exact=True).click()
    wait_for_steps(page, frames, 5)

    for _ in range(3):
        before = frames[-1][0]
        nav.get_by_text("Dataset", exact=True).click()
        expect(canvas).to_be_hidden()
        hidden_draws = canvas.evaluate("(canvas) => window.droneLabDrawCounts.get(canvas)")
        wait_for_steps(page, frames, before + 4)
        assert canvas.evaluate("(canvas) => window.droneLabDrawCounts.get(canvas)") == hidden_draws
        nav.get_by_text("Model", exact=True).click()
        expect(canvas).to_be_visible()
        start_step, start_position = frames[-1]
        wait_for_steps(page, frames, start_step + 4)
        assert frames[-1][1] != start_position
        assert canvas.evaluate("(canvas) => window.droneLabDrawCounts.get(canvas)") > hidden_draws

    print(f"Warehouse filters and three live Model → Dataset → Model switches passed through step {frames[-1][0]}.")
    page.get_by_role("button", name="Stop Training", exact=True).click()


def wait_for_steps(page: Page, frames: list, step: int) -> None:
    deadline = monotonic() + 30
    while not frames or frames[-1][0] < step:
        if monotonic() >= deadline:
            raise AssertionError(f"Training failed to reach step {step}; latest frame {frames[-1:]}")
        page.wait_for_timeout(100)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8420")
    args = parser.parse_args()
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(headless=True, args=["--enable-unsafe-swiftshader"])
        page = browser.new_page(viewport={"width": 1480, "height": 990}, reduced_motion="reduce")
        try:
            exercise(page, args.url)
        finally:
            browser.close()


if __name__ == "__main__":
    main()
