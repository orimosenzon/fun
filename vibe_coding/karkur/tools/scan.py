"""Read only the beginning of publicly downloadable photos, keeping selected metadata."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
import requests, json, random, hashlib, threading, io, time, sys
from PIL import Image
from PIL.TiffImagePlugin import ImageFileDirectory_v2
base=Path(__file__).resolve().parents[1]
cache=base/'cache'
cache.mkdir(exist_ok=True,mode=0o700)
local=threading.local()

def coords(exif):
    gps=exif.get_ifd(34853)
    if not all(k in gps for k in [1,2,3,4]):return
    def axis(dms,d):
        return round(sum(float(t)/60**i for i,t in enumerate(dms))*(-1 if d in ['S','W'] else 1),6)
    return [axis(gps[2],gps[1]),axis(gps[4],gps[3])]

def examine(data):
    try:
        im=Image.open(io.BytesIO(data))
        width,height=im.size
        exif=im.getexif()
    except (OSError,ValueError):
        start=data.find(b'Exif\x00\x00')
        if start<0:raise
        exif=Image.Exif()
        exif.load(data[start:])
        details=exif.get_ifd(34665)
        width,height=details.get(40962,0),details.get(40963,0)
        if not width:raise ValueError()
    if exif.get(274,1) in [5,6,7,8]:width,height=height,width
    details=exif.get_ifd(34665)
    return {'w':width,'h':height,'taken':details.get(36867) or details.get(36868),'gps':coords(exif),'artist':str(exif.get(315,'')).strip('\0 '),'camera':str(exif.get(272,'')),'fingerprint':hashlib.sha256(data[:65536]).hexdigest()}

def read(row):
    id=row[0]
    if not hasattr(local,'session'):local.session=requests.Session()
    for attempt in range(3):
        try:
            size=65536 if attempt==0 else 262144
            with local.session.get('https://drive.usercontent.google.com/download',params={'id':id,'export':'download'},headers={'Range':f'bytes=0-{size-1}'},timeout=(8,20),stream=True) as r:
                if r.status_code in (403,429):
                    time.sleep(4*(attempt+1))
                r.raise_for_status()
                data=next(r.iter_content(size))
                return id,examine(data)
        except Exception as exc:
            msg=type(exc).__name__+str(getattr(getattr(exc,'response',None),'status_code',''))
            time.sleep(.25+random.random())
    return id,{'error':msg}

def scan():
    rows=json.loads((cache/'list.json').read_text())
    log=cache/'headers.jsonl'
    done={key for key,result in (json.loads(line) for line in log.read_text().splitlines()) if not result.get('error')} if log.exists() else set()
    rows=[row for row in rows if row[0] not in done]
    random.Random(44).shuffle(rows)
    print(len(rows),'remaining',flush=True)
    with log.open('a') as output,ThreadPoolExecutor(max_workers=12) as pool:
        work=[pool.submit(read,row) for row in rows]
        fail=gps=0
        for i,future in enumerate(as_completed(work),1):
            key,entry=future.result()
            fail+=int('error' in entry)
            gps+=int(bool(entry.get('gps')))
            print(json.dumps([key,entry]),file=output,flush=True)
            if i%250==0 or i==len(rows):print('Examined',i,'errors',fail,'geotags',gps,flush=True)
            if i>=40 and fail>i*.4:
                for f in work:f.cancel()
                print("Too many failures, stopping.",flush=True)
                break
if __name__=='__main__':scan()
