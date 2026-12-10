"""The link preview (og:image) of the player page points at an image that exists, with its true size.
Carmit picked share.jpg on 10/12/2026 (gever 8YWP0xZMC8Uk68M8UitO); WhatsApp shows nothing if the file is missing.

Usage: python3 tools/test_share_image.py [base url of app/]
"""
import io
import re
import sys
import urllib.parse
import urllib.request

from PIL import Image

base = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8767/vibe_coding/כרמית/app/"
base = urllib.parse.quote(base, safe=":/")
html = urllib.request.urlopen(base + "index.html").read().decode()
meta = lambda p: re.search(rf'<meta property="og:{p}" content="([^"]+)"', html).group(1)

image = meta("image")
assert image.endswith("/app/share.jpg"), image
data = urllib.request.urlopen(base + "share.jpg").read()
w, h = Image.open(io.BytesIO(data)).size
assert (str(w), str(h)) == (meta("image:width"), meta("image:height")), (w, h)
print("OK share image", w, h)
