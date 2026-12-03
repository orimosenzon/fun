-- The member's say over pushes, on every device of theirs and kept here, not on the device.
--
-- A quiet time: until this moment no push goes out to the member at all. Whatever comes waits
-- on the notices page and in the messages, as always. Empty when there is no quiet time.
ALTER TABLE users ADD COLUMN push_quiet_until INTEGER;

-- People whose doings are not pushed to the member: their messages, their comments, their
-- feelings and their posts still come, on the page and in the conversation, only without a
-- push. The other side is not told.
CREATE TABLE push_silenced (
  user_id INTEGER NOT NULL REFERENCES users (id),
  other_id INTEGER NOT NULL REFERENCES users (id),
  created_at INTEGER NOT NULL,
  PRIMARY KEY (user_id, other_id)
);

-- When the writer of a message was last pushed about a feeling on it, so that choosing a feeling
-- again and again rings the phone at most once a day, as with feelings on posts.
ALTER TABLE messages ADD COLUMN felt_pushed_at INTEGER;
