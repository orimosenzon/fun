// node tools/test_boti_log.mjs : the diary of Boti, with a home, a network and a Claude that are all fake.
import assert from 'node:assert/strict';
import { execFileSync, spawn } from 'node:child_process';
import { createServer } from 'node:http';
import { chmodSync, existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { cut, write } from './boti_log.mjs';

const home = mkdtempSync(join(tmpdir(), 'boti-log-'));
const root = join(home, 'fun/vibe_coding');
const config = join(home, '.config/free-network');
for (const folder of ['game', 'unlisted/secret', 'unlisted/personal']) mkdirSync(join(root, folder), { recursive: true });
mkdirSync(join(config, 'boti-outbox'), { recursive: true });
const git = (folder, ...args) => execFileSync('git', ['-C', folder, '-c', 'user.name=t', '-c', 'user.email=t@t', ...args], { encoding: 'utf8' });
writeFileSync(join(root, '.gitignore'), 'unlisted\n');
for (const repo of [root, join(root, 'unlisted')]) {
  git(repo, 'init', '-q');
  git(repo, 'config', 'user.name', 't');
  git(repo, 'config', 'user.email', 't@t');
}
const log = (project) => {
  const file = join(root, project, 'memory/boti-log.md');
  return existsSync(file) ? readFileSync(file, 'utf8') : '';
};

// Cutting
assert.deepEqual(cut('שלום'), { reply: 'שלום', entries: [] });
assert.equal(cut('שלום\n@@יומן@@\n[{"project":"game"}]').reply, 'שלום');
assert.equal(cut('שלום\n@@יומן@@\n```json\n[{"project":"game"}]\n```').entries[0].project, 'game');
assert.deepEqual(cut('שלום\n@@יומן@@\n[{oops'), { reply: 'שלום', entries: [] });

// A message on a private project and a public one: its words are only in the private diary
write(root, [{ project: 'game', done: 'תיקון' }, { project: 'unlisted/secret', done: 'סוד' }], ['מילים פרטיות']);
assert.ok(!log('game').includes('מילים פרטיות') && log('game').includes('תיקון') && !log('game').includes('סוד'));
assert.ok(log('unlisted/secret').includes('מילים פרטיות'));
// What must not be public is cut from the public diary, also when it is in the summary
write(root, [{ project: 'game', done: 'שמרתי את 1234', omit: ['1234'] }], ['הסיסמה 1234']);
assert.ok(!log('game').includes('1234') && log('game').includes('[הושמט]'));
// No project, a wrong one, or a way out of the folder: private
for (const project of [undefined, 'nothing', '../..', 'unlisted', 'game/../..', '.git']) write(root, [{ project }], [`אבוד ${project}`]);
write(root, [], ['בלי בלוק']);
assert.ok(log('unlisted/personal').includes('אבוד ../..') && log('unlisted/personal').includes('בלי בלוק'));
assert.ok(!log('game').includes('אבוד'));

// The whole way: a message arrives, Claude answers, Ori gets the answer without the block
let messages = [{ id: 1, body: 'תוסיף ניקוד', mine: false }];
const sent = [];
const server = createServer((request, response) => {
  let body = '';
  request.on('data', (part) => { body += part; }).on('end', () => {
    const ori = { id: 1, name: 'אורי' };
    let out = {};
    if (request.method === 'POST') sent.push(JSON.parse(body).body);
    else if (request.url === '/api/messages') out = { conversations: [{ user: ori, last: messages.at(-1) }] };
    else out = { messages, canSend: true };
    response.setHeader('Content-Type', 'application/json');
    response.end(JSON.stringify(out));
  });
});
await new Promise((done) => server.listen(0, done));
writeFileSync(join(config, 'boti-session'), 'x');
const claude = join(home, 'claude');
const run = (script) => new Promise((done) => {
  writeFileSync(claude, `#!/bin/sh\ncat >/dev/null\n${script}\n`);
  chmodSync(claude, 0o755);
  const child = spawn(process.execPath, [new URL('./boti.mjs', import.meta.url).pathname, 'answer'], {
    env: { ...process.env, HOME: home, CLAUDE_BIN: claude, BOTI_SITE: `http://localhost:${server.address().port}` }, stdio: ['ignore', 'pipe', 'inherit'] });
  let printed = '';
  child.stdout.on('data', (part) => { printed += part; });
  child.on('close', () => done(printed));
});
const says = (text) => `cat <<'EOF'\n${JSON.stringify({ session_id: 's', result: text })}\nEOF`;

await run('exit 1');   // a failure: the words wait
assert.ok(!log('game').includes('תוסיף ניקוד') && sent.at(-1).includes('תקלה'));
messages = [...messages, { id: 2, body: sent.at(-1), mine: true }, { id: 3, body: 'המשך', image: 'a', mine: false }];
writeFileSync(join(root, 'other.txt'), 'work of another session');
git(root, 'add', 'other.txt');
await run(says('הוספתי.\n\n@@יומן@@\n[{"project":"game","done":"ניקוד","open":"בדיקה"}]'));
assert.equal(sent.at(-1), 'הוספתי.');
assert.ok(/תוסיף ניקוד[\s\S]*המשך \[צירף תמונה\][\s\S]*\*\*נעשה:\*\* ניקוד[\s\S]*\*\*פתוח:\*\* בדיקה/.test(log('game')));
assert.ok(!existsSync(join(config, 'boti-log-pending.json')));
// The commit holds the diary only, and what another session staged is still staged
assert.equal(git(root, 'show', '--name-only', '--format=', 'HEAD').trim(), 'game/memory/boti-log.md');
assert.ok(git(root, 'status', '--short').includes('A  other.txt'));

server.close();
rmSync(home, { recursive: true });
console.log('diary of Boti: all passed');
