#!/usr/bin/env python3
"""שרת מקומי בלי מטמון (כרום מחזיק JS ישן): python3 tools/serve.py [port]"""
import functools, http.server, sys
from pathlib import Path
class H(http.server.SimpleHTTPRequestHandler):
    def end_headers(self): self.send_header('Cache-Control', 'no-store'); super().end_headers()
http.server.ThreadingHTTPServer(('127.0.0.1', int(sys.argv[1]) if len(sys.argv) > 1 else 8801), functools.partial(H, directory=str(Path(__file__).resolve().parent.parent))).serve_forever()
