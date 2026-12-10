// The diary of the work Ori does with Boti. A session in the terminal ends with a summary file; a
// conversation on the network has no end, so every answer leaves an entry of its own in
// <project>/memory/boti-log.md: Ori's words exactly as written, what was done, what was decided and
// what is still open. The session-start and session-end skills read it.
//
// Claude says which project it was, in a block after MARK that Ori never sees; the words are copied
// here, by code. The repository of the project decides who can read them: a public project is
// public, unlisted/ and haskala/ are private. When nobody said which project, or said it badly,
// the entry goes to a private place and never to a public one.
import { execFileSync } from 'node:child_process';
import { appendFileSync, existsSync, mkdirSync, statSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

export const MARK = '@@יומן@@';
const UNKNOWN = 'unlisted/personal';
const AUTHOR = 'בוטי <boti@derech-kitzur.invalid>';
const HEAD = `# יומן בוטי

העבודה שאורי עשה עם בוטי בהודעות ברשת החופשית, מהישן לחדש. נכתב אוטומטית אחרי כל תשובה
(free_network/tools/boti_log.mjs). ההודעות של אורי מועתקות מילה במילה.
`;

const isPrivate = (project) => /^(unlisted|haskala)(\/|$)/.test(project);

// Claude's answer, cut into the words for Ori and the entries for the diary.
export function cut(said) {
  const at = said.lastIndexOf(MARK);
  if (at < 0) return { reply: said.trim(), entries: [] };
  const block = said.slice(at + MARK.length);
  let entries = [];
  try {
    entries = JSON.parse(block.slice(block.indexOf('['), block.lastIndexOf(']') + 1));
  } catch {}
  return { reply: said.slice(0, at).trim(), entries: Array.isArray(entries) ? entries.filter((entry) => entry && typeof entry === 'object') : [] };
}

// A folder of a project: its name, or one level inside unlisted/. Anything else is not one.
function known(root, project) {
  if (typeof project !== 'string') return false;
  const name = project.replace(/\/+$/, '');
  if (!/^(unlisted\/)?[^/.\\][^/\\]*$/.test(name) || name === 'unlisted') return false;
  const path = join(root, name);
  return existsSync(path) && statSync(path).isDirectory();
}

function fenced(words) {
  const longest = Math.max(2, ...(words.match(/`+/g) ?? []).map((run) => run.length));
  const fence = '`'.repeat(longest + 1);
  return `${fence}text\n${words}\n${fence}`;
}

const line = (title, text) => (typeof text === 'string' && text.trim() ? `\n**${title}:** ${text.trim()}\n` : '');

// Writes the entries and returns the files that changed. `words` are Ori's messages, in order.
export function write(root, entries, words, when = new Date()) {
  let list = entries.map((entry) => (known(root, entry.project)
    ? { ...entry, project: entry.project.replace(/\/+$/, '') }
    : { ...entry, project: UNKNOWN, unknown: String(entry.project ?? '') }));
  if (!list.length) list = [{ project: UNKNOWN, unknown: '' }];
  // Messages about a private project together with a public one: the words stay in the private diary.
  const secret = list.some((entry) => isPrivate(entry.project));
  const omit = list.flatMap((entry) => (Array.isArray(entry.omit) ? entry.omit : [])).filter((part) => typeof part === 'string' && part.trim());
  const clean = (text) => omit.reduce((all, part) => all.replaceAll(part, '[הושמט]'), String(text ?? ''));
  const stamp = when.toLocaleString('sv-SE', { timeZone: 'Asia/Jerusalem' }).slice(0, 16);
  const files = [];
  for (const entry of list) {
    const folder = join(root, entry.project, 'memory');
    mkdirSync(folder, { recursive: true });
    const file = join(folder, 'boti-log.md');
    if (!existsSync(file)) writeFileSync(file, HEAD);
    const open = isPrivate(entry.project);
    const said = secret && !open
      ? '_ההודעה עסקה גם בעניין פרטי, ולכן היא שמורה רק ביומן הפרטי._'
      : words.map((text) => fenced(open ? text : clean(text))).join('\n\n');
    const tidy = open ? (text) => text : (text) => (typeof text === 'string' ? clean(text) : text);
    appendFileSync(file, `\n## ${stamp}\n\n${said}\n${'unknown' in entry ? line('פרויקט לא זוהה', entry.unknown || 'בוטי לא ציין') : ''}${line('נעשה', tidy(entry.done))}${line('הוחלט', tidy(entry.decided))}${line('פתוח', tidy(entry.open))}`);
    if (!files.includes(file)) files.push(file);
  }
  return files;
}

// One local commit for each diary, of that file and nothing else, whatever other sessions have
// staged. It is not pushed: a push is a deploy in some projects, and it goes out with the next one.
// The hook is skipped because it rebuilds the projects page out of work in progress.
export function commit(files) {
  for (const file of files) {
    const git = (...args) => execFileSync('git', ['-C', join(file, '..'), ...args], { encoding: 'utf8', stdio: ['ignore', 'pipe', 'pipe'] });
    try {
      git('add', '--', file);
      git('commit', '-q', '--no-verify', '--author', AUTHOR, '-m', 'יומן בוטי: עבודה עם אורי דרך הרשת', '--', file);
    } catch (error) {
      console.log(`diary written and not committed, ${file}: ${String(error.stderr || error.message).trim().slice(0, 200)}`);
    }
  }
}
