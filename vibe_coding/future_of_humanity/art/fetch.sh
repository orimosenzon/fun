#!/bin/bash
# מוריד את נתוני המקור למפה: גבהים (Terrain Tiles, AWS Open Data), צבע קרקע (NASA Blue Marble), גבולות (Natural Earth)
cd "$(dirname "$0")"; mkdir -p cache/elev; cd cache
curl -sL -o bluemarble.jpg https://cdn.jsdelivr.net/npm/three-globe/example/img/earth-blue-marble.jpg
curl -sL -o countries.json https://cdn.jsdelivr.net/npm/world-atlas@2/countries-110m.json
for x in $(seq 4 31); do for y in $(seq 3 21); do echo "$x $y"; done; done | xargs -P 16 -n 2 sh -c '[ -s elev/$0_$1.png ] || curl -s --retry 3 -o elev/$0_$1.png https://s3.amazonaws.com/elevation-tiles-prod/terrarium/5/$0/$1.png'
