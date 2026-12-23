"""A rider in the browser: real keys, every screen, and no error allowed. About a minute.  python3 tools/smoke.py OUT"""
import asyncio, pathlib, subprocess, sys
from playwright.async_api import async_playwright
ROOT = pathlib.Path(__file__).resolve().parent.parent; out = pathlib.Path(sys.argv[1]).resolve(); out.mkdir(parents=True, exist_ok=True); PORT = 8831
GPU = ["--use-angle=vulkan", "--enable-features=Vulkan", "--ignore-gpu-blocklist", "--enable-gpu"]
ST = "({mode: dbg.mode, s: game.state, kmh: Math.round(Math.hypot(...game.bike.v)*3.6), agl: +game.bike.agl.toFixed(1), fps: Math.round(game.fps||0), scale: +dbg.scale.toFixed(2)})"
async def desk(b, logs):
    pg = await b.new_page(viewport={"width": 1600, "height": 900}, accept_downloads=True); hook(pg, logs, "desk")
    await pg.add_init_script("localStorage.setItem('foehn.v1', 'ORIGINAL'); localStorage.setItem('foehn-opus.story', '1')")
    await pg.goto(f"http://127.0.0.1:{PORT}/index.html"); await pg.wait_for_function("window.game !== undefined"); await asyncio.sleep(2); await pg.screenshot(path=str(out / "menu.jpg"), type="jpeg")
    await pg.evaluate("dbg.startEvent('first')"); await asyncio.sleep(3.5); k = pg.keyboard
    await k.down("ArrowDown"); await asyncio.sleep(1); await k.up("ArrowDown"); await k.down("KeyW"); await asyncio.sleep(3); await k.up("KeyW"); print("flying", await pg.evaluate(ST))
    await k.down("ArrowRight"); await asyncio.sleep(0.9); await pg.screenshot(path=str(out / "turn.jpg"), type="jpeg"); await k.up("ArrowRight")
    await k.down("ArrowDown"); await asyncio.sleep(1.2); await k.up("ArrowDown"); await k.down("Space"); await asyncio.sleep(1.5); await pg.screenshot(path=str(out / "boost.jpg"), type="jpeg"); await k.up("Space"); print("boost", await pg.evaluate(ST))
    await k.press("KeyQ"); await k.down("ArrowRight"); await asyncio.sleep(1.2); await k.up("ArrowRight"); await k.press("KeyQ")
    for i in range(3): await k.press("KeyC"); await asyncio.sleep(0.5)
    await k.press("KeyC"); await asyncio.sleep(0.5); await k.press("Escape"); await asyncio.sleep(0.4); await pg.click("#pReplay"); await asyncio.sleep(3); await pg.screenshot(path=str(out / "replay.jpg"), type="jpeg"); print("replay", await pg.evaluate(ST))
    async with pg.expect_download(timeout=70000) as dl: await k.press("KeyS")
    d = await dl.value; await d.save_as(str(out / "film.mp4")); print("film", (out / "film.mp4").stat().st_size)
    await pg.evaluate("document.getElementById('vClose').click()"); await asyncio.sleep(0.5); print("after", await pg.evaluate(ST))
    print("the original's record is untouched:", await pg.evaluate("localStorage.getItem('foehn.v1') === 'ORIGINAL'"), await pg.evaluate("Object.keys(localStorage)")); await pg.close()
async def phone(b, logs):
    cx = await b.new_context(viewport={"width": 844, "height": 390}, has_touch=True, is_mobile=True, device_scale_factor=2)
    for q, wx in (("medium", "clear"), ("low", "rain")):
        pg = await cx.new_page(); hook(pg, logs, "phone " + q); await pg.goto(f"http://127.0.0.1:{PORT}/index.html?event=lake&demo&nostory&q={q}&wx={wx}&time=afternoon"); await pg.wait_for_function("window.game !== undefined"); await asyncio.sleep(12); await pg.screenshot(path=str(out / f"phone_{q}.jpg"), type="jpeg"); print("phone", q, await pg.evaluate(ST)); await pg.close()
def hook(pg, logs, tag):
    pg.on("console", lambda m: logs.append(f"{tag}: {m.text}") if m.type in ("error", "warning") else None); pg.on("pageerror", lambda e: logs.append(f"{tag}: PAGE {e}"))
async def main():
    srv = subprocess.Popen([sys.executable, "-m", "http.server", str(PORT), "--bind", "127.0.0.1"], cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL); logs = []
    try:
        async with async_playwright() as p:
            b = await p.chromium.launch(channel="chrome", headless=True, args=GPU); r = await asyncio.gather(desk(b, logs), phone(b, logs), return_exceptions=True); await b.close()
        for x in r:
            if x is not None: print("FAILED", repr(x)[:600])
        for l in dict.fromkeys(logs): print("!", l[:900])
        sys.exit(any(x is not None for x in r) or any("PAGE" in l or "rror" in l for l in logs))
    finally: srv.terminate()
asyncio.run(main())
