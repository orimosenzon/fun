"""The same moments of the same flights in two folders, for before / after pictures.
   python3 tools/compare.py OUT [--root ../foehn] [--only a,b] [--q high]      pictures, three pages at a time
   python3 tools/compare.py OUT --fps [--root ../foehn] [--only a,b]           frame rate without vsync, one page at a time
The flight up to the moment is simulated at once (seeded, so it is the same in both folders)."""
import argparse, asyncio, pathlib, subprocess, sys, time
from playwright.async_api import async_playwright
HERE = pathlib.Path(__file__).resolve().parent.parent
GPU = ["--use-angle=vulkan", "--enable-features=Vulkan", "--ignore-gpu-blocklist", "--enable-gpu"]
FREE = ["--disable-gpu-vsync", "--disable-frame-rate-limit"]
# q: address, t: seconds of flight, free: camera x, height over ground, z, target x y z, fov; near: camera beside the bike
VIEWS = {
  "lake_chase":    dict(q="event=lake&time=afternoon", t=14),
  "lake_fast":     dict(q="event=lake&time=afternoon", t=30),
  "lake_golden":   dict(q="event=lake&time=golden", t=20),
  "gorge":         dict(q="event=gorge&time=afternoon", t=30),
  "first_morning": dict(q="event=first&time=morning", t=16),
  "pass":          dict(q="event=pass&time=noon", t=50),
  "dusk":          dict(q="event=lake&time=dusk", t=22),
  "rain":          dict(q="event=lake&wx=rain", t=22),
  "snow":          dict(q="event=pass&wx=snow", t=30),
  "cockpit":       dict(q="event=lake&cam=cockpit", t=18),
  "castle":        dict(q="event=castle&time=afternoon", t=12),
  "fort":          dict(q="event=castle&time=night", t=22),
  "tunnel":        dict(q="event=ring&time=afternoon", t=140),
  "sky":           dict(q="event=free&time=afternoon", t=0, free=(-1500, 400, 900, 2500, 900, -600, 60)),
  "sun":           dict(q="event=free&time=golden", t=0, free=(1500, 60, 700, -3000, 700, 1400, 60)),
  "grass":         dict(q="event=first&time=afternoon", t=0, free=(-1500, 1.3, 2230, -1300, 1010, 2050, 60)),
  "grass_low":     dict(q="event=first&time=golden", t=0, free=(-1450, 0.9, 2150, -2600, 1080, 2500, 55)),
  "wall":          dict(q="event=free&time=afternoon", t=0, free=(-1500, 400, 900, -800, 1300, 100, 40)),
  "village":       dict(q="event=free&time=afternoon", t=0, free=(840, 120, 2330, 480, 960, 2050, 58)),
  "square":        dict(q="event=free&time=afternoon", t=0, free=(455, 9, 2085, 545, 962, 2010, 60)),
  "lake_castle":   dict(q="event=free&time=afternoon", t=0, free=(1990, 14, 1905, 2075, 936, 2020, 58)),
  "meadow":        dict(q="event=free&time=afternoon", t=0, near=(-14, 1.8, 9)),
}
FPS_VIEWS = ["lake_chase", "gorge", "first_morning", "pass", "rain"]
FF = """async (T) => { const { Autopilot } = await import('./js/sim/autopilot.js'); const a = new Autopilot(game); game.stateT = 0.01;
  for (let i = 0; i < 60 * 400 && game.total < T && game.state !== 'finished'; i++) { game.update(1 / 60, a.update()); game.events.length = 0; } dbg.setCam(CAM); }"""
async def view(b, a, name, fps):
    v = VIEWS[name]; pg = await b.new_page(viewport={"width": a.w, "height": a.w * 9 // 16}); logs = []
    pg.on("console", lambda m: logs.append(m.text) if m.type in ("error", "warning") else None); pg.on("pageerror", lambda e: logs.append("PAGE " + str(e)))
    await pg.goto(f"http://127.0.0.1:{a.port}/index.html?{v['q']}&seed=7&demo&q={a.q}&fixed&nobrief&nostory&{a.extra}")
    await pg.wait_for_function("window.game !== undefined || document.getElementById('err').textContent", timeout=90000)
    if v["t"]: await pg.evaluate(FF.replace("CAM", repr("cockpit" if "cockpit" in v["q"] else "chase")), v["t"])
    if "free" in v:
        x, h, z, lx, ly, lz, f = v["free"]; await pg.evaluate(f"import('./js/sim/terrain.js').then(m => {{ dbg.hud(false); dbg.free({x}, m.surfaceAt({x},{z})+{h}, {z}, {lx}, {ly}, {lz}, {f}) }})")
    if "near" in v:
        dx, h, dz = v["near"]; await pg.evaluate(f"import('./js/sim/terrain.js').then(m => {{ const p = game.bike.p, x = p[0]+({dx}), z = p[2]+({dz}); dbg.hud(false); dbg.free(x, m.surfaceAt(x,z)+{h}, z, p[0], p[1]+1, p[2], 50) }})")
    await asyncio.sleep(1.5)
    if fps: r = await pg.evaluate("new Promise(r => { let n = 0; const t0 = performance.now(); const f = () => { n++; const d = performance.now() - t0; d > 3000 ? r(n / d * 1000) : requestAnimationFrame(f); }; f(); })"); print(f"{name:14s} {r:6.1f} fps", flush=True)
    else: await pg.screenshot(path=str(a.out / f"{name}.jpg"), type="jpeg", quality=88); print(name, await pg.evaluate("({s: game.state, cp: game.cp, kmh: Math.round(Math.hypot(...game.bike.v) * 3.6)})"), flush=True)
    for l in dict.fromkeys(logs): print("   !", name, l[:1800])
    await pg.close()
async def main():
    ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("--root", default=str(HERE)); ap.add_argument("--only", default=""); ap.add_argument("--port", type=int, default=8811); ap.add_argument("--q", default="high"); ap.add_argument("--extra", default=""); ap.add_argument("--fps", action="store_true"); ap.add_argument("--w", type=int, default=1600)
    a = ap.parse_args(); a.out = pathlib.Path(a.out).resolve(); a.out.mkdir(parents=True, exist_ok=True)
    names = a.only.split(",") if a.only else FPS_VIEWS if a.fps else list(VIEWS)
    srv = subprocess.Popen([sys.executable, "-m", "http.server", str(a.port), "--bind", "127.0.0.1"], cwd=a.root, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        async with async_playwright() as p:
            b = await p.chromium.launch(channel="chrome", headless=True, args=GPU + (FREE if a.fps else [])); sem = asyncio.Semaphore(1 if a.fps else 3)
            async def job(n):
                async with sem:
                    try: await asyncio.wait_for(view(b, a, n, a.fps), 100)
                    except Exception as e: print("FAILED", n, repr(e)[:300], flush=True)
            t0 = time.time(); await asyncio.gather(*[job(n) for n in names]); print(f"{time.time()-t0:.0f}s"); await b.close()
    finally: srv.terminate()
asyncio.run(main())
