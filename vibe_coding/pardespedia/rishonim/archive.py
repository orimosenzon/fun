"""Read-only client for the Beit Harishonim archive catalog (phk.keysofthost.com).

Keys Soft "Data Vision": every call is a POST to /api/servicecall. The server
is slow and flaky (calls of 10-40 s), so: one request at a time, 40 s timeout,
retries, and a pause after each call. Never touch the site's contact form.
Survey and API notes: ~/.cache/pardespedia_rishonim/archive_survey_2026-12-08.md
"""
import json
import time
import urllib.request

API = "https://api4032.keysofthost.com/api"
GID = "0f8fad5b-d9cb-469f-a165-70867728950e"
HEADERS = {"Content-Type": "application/json", "Origin": "https://phk.keysofthost.com",
           "Referer": "https://phk.keysofthost.com/", "accesstoken": "undefined",
           "currentinstid": "undefined", "currentrole": "undefined", "currentlang": "he",
           "userinstslist": "", "Accept": "*/*",
           "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 Chrome/138.0 Safari/537.36"}


def item_url(n) -> str:
    """The stable deep link to a catalog record."""
    return f"https://phk.keysofthost.com/#/item-details/entities_{n}-A"


def _open(req, tries=4):
    for k in range(tries):
        try:
            return urllib.request.urlopen(req, timeout=40).read()
        except Exception:
            if k == tries - 1:
                raise
            time.sleep(8)


def call(method, params, pause=2.0):
    body = json.dumps({"calls": [{"Id": GID, "methodName": method, "parameters": params}]}).encode()
    r = json.loads(_open(urllib.request.Request(API + "/servicecall", data=body, headers=HEADERS)))
    time.sleep(pause)
    return r["calls"][0]["callResult"]["data"]


def entity(n) -> dict:
    """title, description, date, code, fondName ... of record n."""
    return call("getEntityView", {"entityName": "entityLangView", "safeId": f"entities_{n}-A"})["entity"]


def files(n) -> list:
    return call("getEntityFilesForEntry", {"safeId": f"entities/{n}-A"})


def download(n, file_id) -> bytes:
    """Full-size bytes of one file of record n (file_id like 'FileEntities/3269-A').
    UrlFull answers with a signed S3 link valid for five minutes."""
    fid = file_id.replace("/", "_")
    meta = _open(urllib.request.Request(f"{API}/Files/entities_{n}-A/{fid}/UrlFull", headers=HEADERS))
    url = json.loads(meta)
    if isinstance(url, dict):
        url = url.get("url") or url.get("Url") or next(v for v in url.values() if isinstance(v, str) and v.startswith("http"))
    time.sleep(2)
    return _open(urllib.request.Request(url, headers={"User-Agent": HEADERS["User-Agent"]}))
