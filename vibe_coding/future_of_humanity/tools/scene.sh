#!/bin/bash
# מצלם משחק אוטומטי בחודש נתון: tools/scene.sh out.png אסטרטגיה חברה זרע חודש ["JS נוסף"] [רוחב] [גובה]
cd "$(dirname "$0")"
J="(async()=>{const B=await import('/js/bots.js'),{S,V,begin}=G\$;const st=B.STRATEGIES['$2'],g=S.newGame('$3',$4);while(!g.ended&&g.t<$5){S.step(g,.1,B.rivalAI);st.play(g,.1);while(g.queue.length&&!g.ended)st.event(g)}begin(g);G\$.set('speed',0);${6:-0};return [g.t,g.cult,g.tension,JSON.stringify(g.ended)].join()})()"
timeout 50 /usr/bin/python3 shot.py "$1" "$J" 5 ${7:-1500} ${8:-860}
