"""Convert a small public OSM extract into local street geometry for the archive."""
import json,sys
from pathlib import Path
root=Path(__file__).resolve().parents[1]
items=json.load(open(sys.argv[1]))['elements']
nodes={x['id']:[round(x['lat'],6),round(x['lon'],6)] for x in items if x['type']=='node'}
features=[]
for x in items:
    if x['type']!='way':continue
    t=x.get('tags',{})
    if 'building' in t:k='house'
    elif t.get('landuse','') in ['farmland','orchard','forest','meadow','grass','cemetery','plant_nursery'] or t.get('leisure')=='park' or t.get('natural') in ('wood','scrub','grassland'):k='green'
    elif t.get('amenity')=='parking':k='parking'
    elif 'highway' in t:
        k={'trunk':'main','secondary':'secondary','tertiary':'secondary','primary':'main','path':'path','cycleway':'path','footway':'path','service':'lane','track':'lane'}.get(t['highway'],'road')
    else: continue
    pts=[nodes[i] for i in x['nodes'] if i in nodes]
    if len(pts)>1: features.append([k,pts])
target=root/'assets/streets.js'
target.write_text('// © OpenStreetMap contributors, ODbL 1.0. https://www.openstreetmap.org/copyright\nwindow.streets='+json.dumps(features,separators=(',',':'))+';\n')
print(len(features),'map features')
