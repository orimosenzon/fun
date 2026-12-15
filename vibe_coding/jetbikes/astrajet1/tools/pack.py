"""Produce one portable HTML file. Run from any folder with Python 3."""
import re, json, mimetypes
from pathlib import Path
from base64 import b64encode

ROOT=Path(__file__).resolve().parents[1]
def encode(data):
    return b64encode(data).decode('ascii')

def module(path):
    source=path.read_text()
    def absolute(match):
        file=(path.parent/match[1]).resolve()
        return "from 'aj/"+file.relative_to(ROOT).as_posix()+"'"
    source=re.sub(r"""from\s+['"](\.{1,2}/[^'"]+)['"]""",absolute,source)
    # Keep the file:// build independent of fetch permissions and origins.
    source=re.sub(r"""fetch\(('assets/[^']+')\)""",r"fetch(window.ajFiles[\1])",source)
    source=source.replace('loader.load(`assets/ground/${name}.jpg`','loader.load(window.ajFiles[`assets/ground/${name}.jpg`]')
    if path.name=='story.js':
        source=re.sub(r"new URL\((['`])../../(assets/.*?)(['`]), import.meta.url\).href",r"window.ajFiles[\1\2\3]",source)
    if path.name=='land.js':
        source=source.replace('url+file','window.ajFiles[url+file]').replace('url+name','window.ajFiles[url+name]')
    if path.name=='hud.js':
        source=source.replace("'assets/chart.png'", "window.ajFiles['assets/chart.png']")
    return 'data:text/javascript;base64,'+encode(source.encode())

html=(ROOT/'index.html').read_text()
html=re.sub(r'<link rel="(manifest|icon|apple-touch-icon)"[^>]*>', '',html)
html=html.replace('</head>','<link rel="icon" href="data:image/png;base64,'+encode((ROOT/'icon-192.png').read_bytes())+'"></head>')
for name in ['astra.css','alps.css','cockpit.css']:
    css=(ROOT/name).read_text()
    css=css.replace('url(assets/astra.jpg)','var(--poster)').replace('url(assets/alps.png)','var(--alps)')
    for font in (ROOT/'assets').glob('*.woff2'):
        css=css.replace('url(assets/'+font.name+')','url(data:font/woff2;base64,'+encode(font.read_bytes())+')')
    html=html.replace('<link rel="stylesheet" href="'+name+'">','<style>'+css+'</style>')
files={p.relative_to(ROOT).as_posix():[mimetypes.guess_type(p.name)[0] or 'application/octet-stream',encode(p.read_bytes())]
       for p in sorted((ROOT/'assets').rglob('*')) if p.suffix in {'.bin','.png','.jpg','.json','.mp3','.mp4'}}
bundle="""<script>
window.ajFiles={};
for(const [name,[type,b64]] of Object.entries(FILES)){
  const bytes=atob(b64),a=new Uint8Array(bytes.length);
  for(let k=0;k<a.length;k++)a[k]=bytes.charCodeAt(k);
  window.ajFiles[name]=URL.createObjectURL(new Blob([a],{type}));
}
for(const [key,file] of [['--poster','astra.jpg'],['--alps','alps.png']])
  document.documentElement.style.setProperty(key,'url('+window.ajFiles['assets/'+file]+')');
</script>""".replace('FILES',json.dumps(files))
modules={'aj/'+p.relative_to(ROOT).as_posix():module(p) for folder in ['lib','js']
         for p in sorted((ROOT/folder).rglob('*')) if p.suffix in {'.mjs','.js'}}
bundle+='<script type="importmap">'+json.dumps({'imports':modules})+'</script>\n'
bundle+='<script type="module">import "aj/js/main.js"</script>\n'
for path in ['lib/LICENSE','lib/mp4-muxer.LICENSE','assets/OFL.txt','assets/CREDITS.md','assets/models/CREDITS.md','assets/ground/CREDITS.md']:
    bundle+='<script type="text/plain">'+(ROOT/path).read_text()+'</script>\n'
out=ROOT/'standalone.html'
out.write_text(html.replace('<script type="module" src="js/main.js"></script>',bundle))
print(f'Built {out.name} ({out.stat().st_size/1048576:.1f} MiB, {len(files)} assets, {len(modules)} modules)')
