"""The answers shown in the video are real: the same agent, flags and prompt that answer an editor in ask_cron.sh,
asked one question after another. Nothing is written to the worker, so nobody's conversation is touched."""
import json, pathlib, subprocess, time, uuid, re
from datetime import datetime, timezone
HERE = pathlib.Path(__file__).parent; ASK = HERE.parent; WS = pathlib.Path.home() / '.cache/derech_kitzur_ask/editor_ws'
(WS / 'live').mkdir(parents=True, exist_ok=True)
for f in ('trails', 'places', 'pending', 'media'):
    subprocess.run(['curl', '-sf', f'https://raw.githubusercontent.com/orimosenzon/derech-kitzur-data/main/data/{f}.json?t={time.time()}', '-o', str(WS / 'live' / f'{f}.json')], check=True)
SCHEMA = re.search(r"SCHEMA='(.*)'", (ASK / 'ask_cron.sh').read_text()).group(1)
Q = ['כמה שבילים יש היום במפה, ומה האורך הכולל שלהם? בקצרה', 'איך אני מאשר שביל שמישהו שלח? בקצרה',
     'יש לי רעיון: להוסיף למפה שכבה של ספסלים, כדי לדעת איפה אפשר לנוח בדרך']
sid, out, earlier = str(uuid.uuid4()), [], []
for i, q in enumerate(Q):
    m = [{'id': f'v{i}', 'name': 'יואב', 'role': 'editor', 'text': q, 'created': datetime.now(timezone.utc).isoformat(), 'status': 'new', 'context': {'w': 390, 'h': 844, 'editor': True}, 'earlier': list(earlier)}]
    msg = 'הודעות חדשות משיחה עם קלוד באפליקציית דרך קיצור (JSON). ענה על כל אחת לפי ההנחיות, והחזר את התשובות במבנה המבוקש.\n\n```json\n' + json.dumps(m, ensure_ascii=False, indent=2) + '\n```'
    t = time.time()
    r = subprocess.run(['claude', '-p', msg, '--model', 'opus', '--restricted', '--strict-mcp-config', '--tools', 'Read,Grep,Glob,WebFetch,WebSearch', '--allowedTools', 'Read,Grep,Glob,WebFetch,WebSearch',
        '--permission-mode', 'dontAsk', '--add-dir', str(ASK.parent), '--max-budget-usd', '3', '--output-format', 'json', '--json-schema', SCHEMA, '--append-system-prompt', (ASK / 'prompt_editor.md').read_text(),
        *(['--resume', sid] if i else ['--session-id', sid])], cwd=WS, capture_output=True, text=True)
    d = json.loads(r.stdout); sid = d.get('session_id', sid); a = d['structured_output']['answers'][0]
    out.append({'q': q, 'a': a['text'], 'secs': round(time.time() - t), 'usd': d.get('total_cost_usd')}); earlier.append({'id': f'v{i}', 'text': q, 'status': a['status'], 'reply': a['text']})
    print(out[-1]['secs'], 'שנ׳', out[-1]['usd'], '\n' + a['text'], '\n---', flush=True)
(HERE / 'answers.json').write_text(json.dumps(out, ensure_ascii=False, indent=1))
