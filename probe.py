"""How fast does Chrome draw the page on this computer? Prints one line per way of starting it."""
import subprocess, sys, tempfile, time
from pathlib import Path
from playwright.sync_api import sync_playwright
from starship_rl.cli import main
from starship_rl.server import ViewerServer

runs = Path(tempfile.mkdtemp()) / "runs"
main(["train", "starship_rl/agents/ppo.py", "--runs", str(runs), "--no-view", "--device", "cpu", "--envs", "16", "--updates", "4", "--versions", "3", "--show", "8", "--name", "small-1"])
server = ViewerServer(runs, current="small-1"); server.start()
WAYS = {
    "swiftshader": ["--use-angle=swiftshader", "--enable-unsafe-swiftshader"],
    "nothing": [],
    "unsafe only": ["--enable-unsafe-swiftshader"],
    "warp": ["--use-angle=d3d11-warp"],
}
CARD = """() => { const g = document.createElement('canvas').getContext('webgl2'); if (!g) return 'no webgl2';
  const e = g.getExtension('WEBGL_debug_renderer_info'); return g.getParameter(e.UNMASKED_RENDERER_WEBGL); }"""
FRAMES = """() => new Promise((done) => { let n = 0; const t0 = performance.now();
  const f = () => { n += 1; const t = performance.now() - t0; if (n >= 20 || t > 15000) done([n, Math.round(t)]); else requestAnimationFrame(f); };
  requestAnimationFrame(f); })"""
with sync_playwright() as p:
    for name, args in WAYS.items():
        t0 = time.time()
        try:
            chrome = p.chromium.launch(channel="chrome", args=args)
            page = chrome.new_page(viewport={"width": 700, "height": 420})
            print(f"== {name}: Chrome {chrome.version}, blank page frames {page.evaluate(FRAMES)}", flush=True)
            print("   card:", page.evaluate(CARD), flush=True)
            page.goto(server.url)
            page.wait_for_selector("#headline .big", timeout=60000)
            print(f"   ready after {time.time() - t0:.1f} s, hint: {page.locator('#hint').text_content()[:60]!r}", flush=True)
            print("   frames, ms:", page.evaluate(FRAMES), flush=True)
            page.locator("#play").click(); print("   paused, frames, ms:", page.evaluate(FRAMES), flush=True)
            chrome.close()
        except Exception as problem:
            print("   problem:", str(problem)[:300].replace("\n", " "), flush=True)
        print(f"   took {time.time() - t0:.1f} s", flush=True)
server.stop()
