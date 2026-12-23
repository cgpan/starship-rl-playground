"""What makes the page hang on Windows once a dialog is open? Each case runs in its own process."""
import subprocess, sys, tempfile, time
from pathlib import Path

SOFT = ["--use-angle=swiftshader", "--enable-unsafe-swiftshader"]
CASES = {  # name: (Chrome options, compare first, extra css, stop the drawing while the dialog is open)
    "as in the test": (SOFT, True, "", False),
    "one version": (SOFT, False, "", False),
    "clear backdrop": (SOFT, True, "dialog::backdrop { background: none !important }", False),
    "no drawing meanwhile": (SOFT, True, "", True),
    "picture hidden": (SOFT, True, "body:has(dialog[open]) #scene { visibility: hidden }", False),
    "default options": ([], True, "", False),
    "warp": (["--use-angle=d3d11-warp"], True, "", False),
}
FRAMES = """(most) => new Promise((done) => { let n = 0; const t0 = performance.now();
  const f = () => { n += 1; const t = performance.now() - t0; if (n >= 20 || t > most) done([n, Math.round(t)]); else requestAnimationFrame(f); };
  requestAnimationFrame(f); })"""

def one(name, url):
    from playwright.sync_api import sync_playwright
    options, compare, css, pause = CASES[name]
    with sync_playwright() as p:
        chrome = p.chromium.launch(channel="chrome", args=options)
        page = chrome.new_page(viewport={"width": 700, "height": 420})
        page.set_default_timeout(9000)
        page.add_init_script("(() => { const real = window.requestAnimationFrame.bind(window); window.requestAnimationFrame = (f) => real((t) => { if (window.__hold && f.name === 'frame') return void setTimeout(() => window.requestAnimationFrame(f), 100); f(t); }); })()")
        page.goto(url); page.wait_for_selector("#headline .big", timeout=30000)
        if css: page.evaluate("(css) => { const s = document.createElement('style'); s.textContent = css; document.head.append(s); }", css)
        page.locator("#play").click()
        if compare: page.locator("#compare").click()
        print("   before:", page.evaluate(FRAMES, 5000), flush=True)
        if pause: page.evaluate("window.__hold = true")
        t = time.time(); page.locator("#open-table").click(); print(f"   opened in {time.time() - t:.1f} s", flush=True)
        print("   while open:", page.evaluate(FRAMES, 5000), flush=True)
        t = time.time()
        try: page.locator("#table-dialog .close").click(); print(f"   closed in {time.time() - t:.1f} s", flush=True)
        except Exception as problem: print("   CLOSE FAILED:", str(problem).splitlines()[0], flush=True)
        print("   finished", flush=True)

if len(sys.argv) > 1:
    one(sys.argv[1], sys.argv[2])
else:
    from starship_rl.cli import main
    from starship_rl.server import ViewerServer
    runs = Path(tempfile.mkdtemp()) / "runs"
    main(["train", "starship_rl/agents/ppo.py", "--runs", str(runs), "--no-view", "--device", "cpu", "--envs", "16", "--updates", "4", "--versions", "3", "--show", "8", "--name", "small-1"])
    server = ViewerServer(runs, current="small-1"); server.start()
    for name in CASES:
        print("==", name, flush=True); t = time.time()
        child = subprocess.Popen([sys.executable, "-u", __file__, name, server.url])
        try: child.wait(45)
        except subprocess.TimeoutExpired:
            print("   STUCK, stopping it", flush=True)
            if sys.platform == "win32": subprocess.run(["taskkill", "/PID", str(child.pid), "/T", "/F"], capture_output=True)
            else: child.kill()
        print(f"   took {time.time() - t:.1f} s", flush=True)
    server.stop()
