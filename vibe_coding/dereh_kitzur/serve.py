#!/usr/bin/env python3
"""Serve the app locally, with nothing kept by the browser.

    python3 serve.py            # http://127.0.0.1:8790/dereh_kitzur/web/
    python3 serve.py 8800

`python3 -m http.server` sends no caching headers, and Chrome then decides for
itself how long a file is good for: a tenth of the time since it last changed.
A script that had not been touched for two weeks is kept for a day and a half,
so the first reload after editing it shows the old one, with nothing to say so
(9/12/2026: a whole new aircraft was "not there"). This sends `no-store` with
everything.

It serves vibe_coding/, the folder above this one, and not this folder: the
flying car and the F-5 import their models from the projects beside this one.
"""
import functools
import os
import sys
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 8790


class Handler(SimpleHTTPRequestHandler):
    def end_headers(self):
        self.send_header("Cache-Control", "no-store, max-age=0")
        super().end_headers()

    def log_message(self, *args):
        pass


if __name__ == "__main__":
    print(f"http://127.0.0.1:{PORT}/dereh_kitzur/web/")
    ThreadingHTTPServer(("127.0.0.1", PORT), functools.partial(Handler, directory=ROOT)).serve_forever()
