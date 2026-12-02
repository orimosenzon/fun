"""מפיק את הסרטון: פותח את web/index.html?render בכרום, מצייר פריים אחרי פריים ומזרים ל-ffmpeg.
  python3 tools/render.py                 -> out/claudia_kod_patuach.mp4
  python3 tools/render.py --stills 1 7 13 -> out/still_*.jpg בזמנים האלה (שניות), לבדיקה מהירה
רץ עם python3 של המערכת (שם מותקן playwright)."""
import functools
import http.server
import subprocess
import sys
import threading
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "out"


def serve():
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(ROOT / "web"))
    handler.log_message = lambda *a: None
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


def main():
    stills = [float(x) for x in sys.argv[2:]] if len(sys.argv) > 1 and sys.argv[1] == "--stills" else None
    OUT.mkdir(exist_ok=True)
    srv = serve()
    with sync_playwright() as p:
        browser = p.chromium.launch(channel="chrome")
        page = browser.new_page(viewport={"width": 1920, "height": 1080})
        page.on("pageerror", lambda e: print("שגיאה בדף:", e))
        page.goto(f"http://127.0.0.1:{srv.server_address[1]}/index.html?render=1")
        page.wait_for_function("window.clipReady")
        info = page.evaluate("window.clipReady")
        canvas = page.locator("#cv")
        if stills is not None:
            for t in stills:
                page.evaluate("t => renderAt(t)", t)
                canvas.screenshot(path=str(OUT / f"still_{t:05.2f}.jpg"), type="jpeg", quality=88)
            print("נשמרו", len(stills), "תמונות ב-out/")
        else:
            fps, n = info["fps"], int(info["total"] * info["fps"])
            target = OUT / "claudia_kod_patuach.mp4"
            ff = subprocess.Popen(
                ["ffmpeg", "-y", "-loglevel", "error", "-f", "image2pipe", "-framerate", str(fps), "-c:v", "mjpeg", "-i", "-",
                 "-i", str(ROOT / "audio" / "song.wav"), "-c:v", "libx264", "-preset", "slow", "-crf", "17", "-pix_fmt", "yuv420p",
                 "-c:a", "aac", "-b:a", "256k", "-shortest", "-movflags", "+faststart", str(target)], stdin=subprocess.PIPE)
            for i in range(n):
                page.evaluate("t => renderAt(t)", i / fps)
                ff.stdin.write(canvas.screenshot(type="jpeg", quality=96))
                if i % 150 == 0:
                    print(f"{i}/{n}", flush=True)
            ff.stdin.close()
            ff.wait()
            print("נכתב", target)
        browser.close()


if __name__ == "__main__":
    main()
