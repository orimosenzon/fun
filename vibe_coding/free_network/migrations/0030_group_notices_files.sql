-- A post in a group is told to the group: a new kind of notice. The kinds are listed in a CHECK,
-- which cannot be changed in place, so the table is built again with the same rows.
CREATE TABLE notices_new (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  user_id INTEGER NOT NULL REFERENCES users (id),
  actor_id INTEGER NOT NULL REFERENCES users (id),
  kind TEXT NOT NULL CHECK (kind IN ('comment', 'reply', 'thread', 'felt', 'share', 'reshare', 'request', 'accepted', 'joined', 'mention', 'grouppost')),
  at INTEGER NOT NULL,
  post_id INTEGER REFERENCES posts (id),
  comment_id INTEGER REFERENCES comments (id),
  share_id INTEGER REFERENCES posts (id),
  opened_at INTEGER
);
INSERT INTO notices_new (id, user_id, actor_id, kind, at, post_id, comment_id, share_id, opened_at)
  SELECT id, user_id, actor_id, kind, at, post_id, comment_id, share_id, opened_at FROM notices;
DROP TABLE notices;
ALTER TABLE notices_new RENAME TO notices;
CREATE INDEX notices_user ON notices (user_id, at);
CREATE UNIQUE INDEX notices_once ON notices (user_id, actor_id, kind, IFNULL(post_id, 0), IFNULL(comment_id, 0))
  WHERE kind IN ('felt', 'share', 'reshare', 'request', 'accepted', 'joined', 'mention');
CREATE INDEX notices_unopened ON notices (user_id, post_id) WHERE opened_at IS NULL;

-- The resources of a group: files of any kind that its members put there for each other, to
-- leaf through and to search. The bytes are kept beside the pictures, under store_key. `kind`
-- is the shelf the file sits on (picture, document, slides...), told from its ending. `words`
-- holds the start of a text file, so a search finds what is written in it.
CREATE TABLE group_files (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  group_id INTEGER NOT NULL REFERENCES network_groups (id),
  owner_id INTEGER NOT NULL REFERENCES users (id),
  store_key TEXT NOT NULL UNIQUE,
  name TEXT NOT NULL,
  note TEXT NOT NULL DEFAULT '',
  kind TEXT NOT NULL,
  type TEXT NOT NULL,
  bytes INTEGER NOT NULL,
  words TEXT,
  created_at INTEGER NOT NULL
);
CREATE INDEX group_files_group ON group_files (group_id, id);
CREATE INDEX group_files_owner ON group_files (owner_id, created_at);
