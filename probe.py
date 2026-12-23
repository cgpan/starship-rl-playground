"""Which part of Chrome stops answering while the page draws in software? One case per computer."""
import sys, tempfile, threading, time
from pathlib import Path

from playwright.sync_api import sync_playwright

from starship_rl.cli import main
from starship_rl.server import ViewerServer

CASE = sys.argv[1]
if CASE == "old":
    Path("starship_rl/viewer/main.js").write_bytes(Path("old_main.js").read_bytes())


def explain(trace, stuck_from):
    """Print what each busy thread of Chrome did while the step was stuck."""
    import collections, json
    data = json.loads(trace)
    events = data["traceEvents"] if isinstance(data, dict) else data
    names, procs, busy = {}, {}, collections.defaultdict(list)
    for e in events:
        if e["ph"] == "M" and e["name"] == "thread_name": names[(e["pid"], e["tid"])] = e["args"]["name"]
        if e["ph"] == "M" and e["name"] == "process_name": procs[e["pid"]] = e["args"]["name"]
        if e["ph"] == "X" and e.get("dur", 0) > 0: busy[(e["pid"], e["tid"])].append(e)
    end = max(e["ts"] for e in events if e.get("ts"))
    print(f"   trace: {len(events)} events, looking at its last {stuck_from:.1f} s", flush=True)
    for key, spans in busy.items():
        spans = [e for e in spans if e["ts"] > end - stuck_from * 1e6]
        tasks = [e for e in spans if e["name"].endswith("RunTask")]
        total = sum(e["dur"] for e in tasks) / 1e6
        if total < 0.03 * stuck_from: continue
        print(f"   {procs.get(key[0], key[0])} / {names.get(key, key[1])}: busy {100 * total / stuck_from:.0f}%, {len(tasks)} tasks, longest {max(e['dur'] for e in tasks) / 1e3:.0f} ms")
        by = collections.Counter()
        for e in spans:
            what = e["name"] + ":" + str(e.get("args", {}).get("src_func", "")) if e in tasks[:0] or e["name"].endswith("RunTask") else e["name"]
            by[what] += e["dur"]
        print("        ", ", ".join(f"{n} {v / 1e3:.0f} ms" for n, v in by.most_common(9)), flush=True)
SOFT = ["--use-angle=swiftshader", "--enable-unsafe-swiftshader"]
INIT = """(() => {
  const log = window.__log = { pictures: [], tasks: [], events: [], beats: [], raf: [] };
  new PerformanceObserver((l) => l.getEntries().forEach((e) => log.tasks.push([Math.round(e.startTime), Math.round(e.duration)]))).observe({ entryTypes: ['longtask'] });
  setInterval(() => log.beats.push(Math.round(performance.now())), 100);
  const real = window.requestAnimationFrame.bind(window);
  let restUntil = 0;
  window.requestAnimationFrame = (f) => real((t) => {
    if (f.name === 'frame') log.raf.push(Math.round(performance.now()));
    if (window.__rest && f.name === 'frame' && performance.now() < restUntil) return void window.requestAnimationFrame(f);
    f(t);
  });
  const get = HTMLCanvasElement.prototype.getContext;
  HTMLCanvasElement.prototype.getContext = function (...a) {
    const gl = get.apply(this, a);
    if (this.id === 'scene' && gl && !gl.__seen) {
      gl.__seen = true;
      const fence = gl.fenceSync.bind(gl), status = gl.getSyncParameter.bind(gl);
      gl.fenceSync = (...b) => { log.pictures.push([Math.round(performance.now())]); return fence(...b); };
      gl.getSyncParameter = (...b) => {
        const v = status(...b), last = log.pictures.at(-1);
        if (v === gl.SIGNALED && last?.length === 1) {
          last.push(Math.round(performance.now()));
          restUntil = last[1] + (last[1] - last[0]);  // as long as the picture took
        }
        return v;
      };
    }
    return gl;
  };
  for (const kind of ['pointermove', 'pointerdown', 'pointerup', 'click']) addEventListener(kind, (e) => log.events.push([kind, Math.round(e.timeStamp), Math.round(performance.now())]), true);
})()"""


def summary(log, now):
    took = sorted(p[1] - p[0] for p in log["pictures"] if len(p) == 2)
    gap = lambda times: max((b - a for a, b in zip(times, times[1:] + [now])), default=0)
    return (f"pictures {len(log['pictures'])}, median {took[len(took) // 2] if took else None} ms, slowest {took[-1:]}, "
            f"longest wait for a picture {gap([p[0] for p in log['pictures']]):.0f}, for a frame {gap(log['raf']):.0f}, "
            f"for a timer {gap(log['beats']):.0f}, longest task {max((t[1] for t in log['tasks']), default=0)}, "
            f"events late by {max((e[2] - e[1] for e in log['events']), default=0)} ms")


runs = Path(tempfile.mkdtemp()) / "runs"
main(["train", "starship_rl/agents/ppo.py", "--runs", str(runs), "--no-view", "--device", "cpu", "--envs", "16",
      "--updates", "4", "--versions", "3", "--show", "8", "--name", "small-1"])
server = ViewerServer(runs, current="small-1")
server.start()
stuck = 0
with sync_playwright() as p:
    chrome = p.chromium.launch(channel="chrome", args=SOFT)
    print("Chrome", chrome.version, flush=True)
    page = chrome.new_page(viewport={"width": 700, "height": 420})
    page.set_default_timeout(12_000)
    page.add_init_script(INIT + (";window.__rest = true" if CASE == "rest" else ""))
    page.goto(server.url + "#run=small-1&version=0&compare=2")
    page.wait_for_selector("#headline > div:nth-child(2)", timeout=60_000)
    print("card:", page.evaluate("(() => { const g = document.createElement('canvas').getContext('webgl2'); return g.getParameter(g.getExtension('WEBGL_debug_renderer_info').UNMASKED_RENDERER_WEBGL) })()"), flush=True)
    start = time.time()
    for n in range(40):
        if time.time() - start > 150 or stuck >= 3:
            break
        if CASE == "old":
            chrome.start_tracing(page=page, categories=["toplevel", "input", "latencyInfo", "viz", "gpu", "ipc", "disabled-by-default-gpu.service"])
        page.evaluate("for (const part of Object.values(window.__log)) part.length = 0")
        times, failed = {}, None
        steps = [
            ("play", lambda: page.locator("#play").click()),
            ("camera", lambda: page.locator("#camera").select_option("follow")),
            ("rocket", lambda: page.mouse.click(350, 140)),
            ("close", lambda: page.locator("#card-close").click()),
            ("table", lambda: page.locator("#open-table").click()),
            ("table close", lambda: page.locator("#table-dialog .close").click()),
        ]
        for name, act in steps:
            t = time.time()
            try:
                act()
            except Exception as problem:
                failed = f"{name}: {str(problem).splitlines()[0]}"
            times[name] = round(time.time() - t, 2)
            if failed:
                break
        if failed:
            stuck += 1
            t = time.time()
            print(f"{n} STUCK at {failed} {times}", flush=True)
        log, now = page.evaluate("[window.__log, performance.now()]")
        if failed:
            print("   the page itself answered after", round(time.time() - t, 2), "s; events", log["events"][-8:], "now", round(now), flush=True)
            print("   last pictures", log["pictures"][-4:], "last frames", log["raf"][-4:], "last beats", log["beats"][-4:], "long tasks", log["tasks"][-6:], flush=True)
        print(n, times, summary(log, now), flush=True)
        if CASE == "old":
            trace = chrome.stop_tracing()
            longest = max(times.values())
            if longest > 3:
                explain(trace, longest)
                break
        if failed:
            page.reload()
            page.wait_for_selector("#headline > div:nth-child(2)", timeout=60_000)
    chrome.close()
print("stuck", stuck, "times", flush=True)
server.stop()
