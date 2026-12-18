"""Cache selected Google photo previews for the landing page (originals stay in Drive)."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import requests, json, sys, random, threading, time
cache=Path(__file__).resolve().parents[1]/'cache'
rows=json.loads((cache/'list.json').read_text())
session=threading.local()
def load(ix):
    row=rows[ix]; file=preview/(row[0]+'.jpg')
    if file.exists() and file.stat().st_size: return True
    if not hasattr(session,'http'):session.http=requests.Session()
    for attempt in range(3):
        try:
            src=f"https://lh3.googleusercontent.com/d/{row[0]}=w{width}" if attempt!=1 else f"https://drive.google.com/thumbnail?id={row[0]}&sz=w{width}"
            r=session.http.get(src,timeout=20)
            if r.ok and r.headers.get('Content-Type','').startswith('image/') and len(r.content)>500:
                file.write_bytes(r.content)
                return True
        except requests.RequestException: pass
        time.sleep(1+attempt)
    return False
if __name__=='__main__':
    width=int(sys.argv[1])
    preview=cache/str(width)
    preview.mkdir(exist_ok=True)
    if '--all' in sys.argv:
        ids=[i for i,r in enumerate(rows) if not (preview/(r[0]+'.jpg')).exists()]
        random.Random(20).shuffle(ids)
    else: ids=[int(i) for i in sys.argv[2:]] or list(range(6))+random.Random(44).sample(range(6,len(rows)),154)
    with ThreadPoolExecutor(max_workers=7) as pool:
        done=[]
        for i in range(0,len(ids),100):
            done.extend(pool.map(load,ids[i:i+100]))
            if len(done)-sum(done)>40:break
    print('Loaded',sum(done),'of',len(done),'images in',width,flush=True)
