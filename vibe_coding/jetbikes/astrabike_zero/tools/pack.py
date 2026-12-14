"""Create a portable, server-free HTML build using only the Python standard library."""
from pathlib import Path
from base64 import b64encode
import json
import re

root = Path(__file__).resolve().parents[1]
assets = root/'assets'
def encode(path):
    return b64encode(path.read_bytes()).decode('ascii')
def script(path):
    content = re.sub(r'from "([^"]+)"', r"from '\1'", path.read_text())
    # Bare names in the local import map are independent of file:// module origins.
    content = re.sub(r"from '(?:\.\./lib/|\./)([^']+)'", r"from 'az/\1'", content)
    if path.name=='land.js':
        content=content.replace('url+file','window.azFiles[file]').replace('url+name','window.azFiles[name]')
    if path.name=='hud.js':
        content=content.replace("'assets/chart.png'", "window.azFiles['chart.png']")
    return 'data:text/javascript;base64,' + b64encode(content.encode()).decode('ascii')
html=(root/'index.html').read_text()
css=(root/'style.css').read_text().replace('url(assets/alps.png)','var(--alps)')
for font in assets.glob('*.woff2'):
    css=css.replace('url(assets/'+font.name+')','url(data:font/woff2;base64,'+encode(font)+')')
html=html.replace('<link rel="stylesheet" href="style.css">','<style>'+css+'</style>')
types={'.jpg':'image/jpeg','.png':'image/png','.json':'application/json','.bin':'application/octet-stream'}
files={p.name:[types[p.suffix],encode(p)] for p in sorted(assets.iterdir()) if p.suffix in types}
bundle="""<script>
window.azFiles={};
for (const [name,[type,b64]] of Object.entries(FILES)){
  const bytes=atob(b64),a=new Uint8Array(bytes.length);
  for(let k=0;k<a.length;k++)a[k]=bytes.charCodeAt(k);
  window.azFiles[name]=URL.createObjectURL(new Blob([a],{type}));
}
document.documentElement.style.setProperty('--alps','url('+azFiles['alps.png']+')');
</script>""".replace('FILES',json.dumps(files))
modules={f'az/{p.name}':script(p) for folder in ['lib','js'] for p in sorted((root/folder).glob('*.js'))}
bundle+='<script type="importmap">'+json.dumps({'imports':modules})+'</script>\n'
bundle+='<script type="module">import "az/main.js"</script>\n'
for lic in [root/'lib/LICENSE', assets/'OFL.txt', assets/'CREDITS.md']:
    bundle+='<script type="text/plain">'+lic.read_text()+'</script>\n'
html=html.replace('<script type="module" src="js/main.js"></script>',bundle)
target=root/'standalone.html'
target.write_text(html)
print(f'Built {target} ({target.stat().st_size/1048576:.1f} MiB)')
