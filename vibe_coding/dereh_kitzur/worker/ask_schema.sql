-- Signing in with Google, and talking to Claude from the app (25/12/2026).
-- D1 database derech-kitzur-ask, binding DB. Apply with
--   npx wrangler d1 execute derech-kitzur-ask --remote --file=ask_schema.sql

-- A signed-in browser. The token lives only in the browser; here, its hash.
CREATE TABLE IF NOT EXISTS sessions (
  hash     TEXT PRIMARY KEY,
  email    TEXT NOT NULL,
  name     TEXT,
  role     TEXT NOT NULL,          -- owner | editor, from the GOOGLE_USERS secret at sign-in
  created  TEXT NOT NULL,
  expires  TEXT NOT NULL
);

-- A Google account that tried to sign in and is not on the list, so the
-- address to add can be read off here rather than asked for.
CREATE TABLE IF NOT EXISTS attempts (
  at     TEXT NOT NULL,
  email  TEXT,
  why    TEXT
);

-- The conversation with Claude. One mailbox; each person sees only their own.
CREATE TABLE IF NOT EXISTS messages (
  id       TEXT PRIMARY KEY,
  who      TEXT NOT NULL,          -- email
  name     TEXT,
  role     TEXT NOT NULL,          -- owner | editor at the time of writing
  text     TEXT NOT NULL,
  image    TEXT,                   -- a picture as a data: URL, or NULL
  context  TEXT,                   -- JSON the app adds: what was on the screen
  created  TEXT NOT NULL,
  status   TEXT NOT NULL DEFAULT 'new',   -- new | working | done | question
  reply    TEXT,
  replied  TEXT
);
CREATE INDEX IF NOT EXISTS messages_who ON messages (who, created);
CREATE INDEX IF NOT EXISTS messages_status ON messages (status);

-- A diary, so a failed sign-in or a message that did not go can be looked up
-- instead of asking the person what they saw.
CREATE TABLE IF NOT EXISTS log (
  id      INTEGER PRIMARY KEY AUTOINCREMENT,
  at      TEXT NOT NULL,
  src     TEXT NOT NULL,           -- browser | server
  kind    TEXT NOT NULL,
  who     TEXT,
  detail  TEXT,
  ua      TEXT
);
CREATE INDEX IF NOT EXISTS log_at ON log (at);

-- What people report from the app: content that should not be there, a request
-- to delete what they sent, a question about privacy (src/reports.js,
-- 31/12/2026). `contact` is what they chose to leave, and is cleared when an
-- editor marks the report handled.
CREATE TABLE IF NOT EXISTS reports (
  id       TEXT PRIMARY KEY,
  at       TEXT NOT NULL,
  kind     TEXT NOT NULL,          -- offensive | privacy | wrong | delete | other
  text     TEXT NOT NULL,
  contact  TEXT,
  item     TEXT,                   -- the id of what was on the screen
  name     TEXT,
  done     TEXT
);
CREATE INDEX IF NOT EXISTS reports_open ON reports (done, at);
