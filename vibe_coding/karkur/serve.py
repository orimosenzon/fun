"""Serve only gallery assets on loopback, never the source inventory or OAuth files."""
import re
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit
import os,sys
os.chdir(Path(__file__).resolve().parent)
class Gallery(SimpleHTTPRequestHandler):
    def list_directory(self,path):
        self.send_error(404)
    def send_head(self):
        path=urlsplit(self.path).path
        if not re.fullmatch(r"/(?:index.html|[a-z]+\.js|style\.css|assets/(?:leaflet/)?[\w.-]+|data/photos\.js|cache/(?:640|2048)/[\w-]+\.jpg)?",path):
            self.send_error(404)
            return
        return super().send_head()
    def end_headers(self):
        if self.path.startswith('/cache/'):
            self.send_header('Cache-Control','private, max-age=86400')
        self.send_header('Referrer-Policy','no-referrer')
        super().end_headers()
    def log_message(self,fmt,*args):
        pass
class Server(ThreadingHTTPServer):
    request_queue_size=64
if __name__=='__main__':
    Server(('127.0.0.1',int(sys.argv[1]) if len(sys.argv)>1 else 8896),Gallery).serve_forever()
