-- A feeling about a private message, the same kinds as on posts and comments: one of the five
-- drawn ones or any single emoji. Only the two people of the conversation can feel about it,
-- each at most once, and choosing again replaces it.
CREATE TABLE message_reactions (
  message_id INTEGER NOT NULL REFERENCES messages (id),
  user_id INTEGER NOT NULL REFERENCES users (id),
  kind TEXT NOT NULL,
  created_at INTEGER NOT NULL,
  PRIMARY KEY (message_id, user_id)
);

-- When the feelings on a message last changed, so an open conversation that asks for news every
-- few seconds also hears about a feeling on an old message.
ALTER TABLE messages ADD COLUMN felt_at INTEGER;
CREATE INDEX messages_felt ON messages (conversation_id, felt_at) WHERE felt_at IS NOT NULL;
