"""Make a compact gallery catalog without any emails, access links or credentials."""
from pathlib import Path
from collections import Counter
import json
root=Path(__file__).resolve().parents[1]
cache=root/'cache'
data=root/'data'
data.mkdir(exist_ok=True)
load=lambda f:json.loads((cache/f).read_text())
items=load('list.json')
owners=load('ownership.json')
checks=load('checks.json')
headers=dict(json.loads(line) for line in (cache/'headers.jsonl').read_text().splitlines())
people=['ilansharif','amosgil','Ori Mosenzon']
seen={}
photos=[]
for i,(id,name,size,created,changed,parent,folders) in enumerate(items):
    head=headers[id]
    if head.get('error') and name.endswith('.acdc'):continue  # ACDSee editing document
    if 'error' in head:raise RuntimeError(f'No metadata for image {i}')
    matched=checks.get(id)
    if matched and matched[0] in seen:
        seen[matched[0]]['duplicates']+=1
        continue
    samples=dict(owners[parent])
    group=set(samples.values())
    assert len(group)==1
    account=matched[1] if matched else samples.get(id,list(group)[0])
    assert account in group
    taken=head['taken']
    photo=dict(n=i,id=id,date=taken[:10].replace(':','-') if taken else '',time=taken[11:16] if taken else '',
               owner=people.index(account),w=head['w'],h=head['h'],camera=head['camera'],file=name,
               artist=head.get('artist',''),direct=bool(matched or id in samples),duplicates=0)
    if head['gps']:photo['gps']=head['gps']
    if matched:seen[matched[0]]=photo
    photos.append(photo)
print(len(photos),'unique images,',len(set(t['date'] for t in photos if t['date'])),'dates;',Counter(t['owner']for t in photos))
print('Dates',min(t['date'] for t in photos if t['date']),max(t['date'] for t in photos),
      'GPS',sum('gps' in t for t in photos),'no date',sum(not t['date'] for t in photos))
(data/'photos.js').write_text('window.photos='+json.dumps(photos,separators=(',',':'),ensure_ascii=False)+';\n')
