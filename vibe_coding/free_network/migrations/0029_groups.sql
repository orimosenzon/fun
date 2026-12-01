-- Groups, the simple kind: a name, a few words about it, and the members who joined. Any member
-- of the network can find a group and join it; only those who joined read and write its posts.
-- A post written in a group belongs to it (posts.group_id) and is read only there: not in the
-- feed, not on the writer's page, not in the update, and it cannot be shared out of the group.
CREATE TABLE network_groups (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  name TEXT NOT NULL,
  about TEXT NOT NULL DEFAULT '',
  created_by INTEGER NOT NULL REFERENCES users (id),
  created_at INTEGER NOT NULL
);

CREATE TABLE group_members (
  group_id INTEGER NOT NULL REFERENCES network_groups (id),
  user_id INTEGER NOT NULL REFERENCES users (id),
  joined_at INTEGER NOT NULL,
  PRIMARY KEY (group_id, user_id)
);
CREATE INDEX group_members_user ON group_members (user_id);

ALTER TABLE posts ADD COLUMN group_id INTEGER REFERENCES network_groups (id);
CREATE INDEX posts_group ON posts (group_id, id) WHERE group_id IS NOT NULL;
