-- The network opens its door: anyone may make an account with their own address, with Google
-- or with a letter. What follows is what that needs.

-- Who asked for what from which internet address, so that one address cannot flood the admin's
-- Gmail with letters or fill the network with accounts. Only a hash of the address is kept,
-- and a row lives a day.
CREATE TABLE arrivals (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  kind TEXT NOT NULL CHECK (kind IN ('letter', 'account')),
  ip_hash TEXT NOT NULL,
  created_at INTEGER NOT NULL
);
CREATE INDEX arrivals_ip ON arrivals (ip_hash, kind, created_at);
CREATE INDEX arrivals_kind ON arrivals (kind, created_at);

-- How the member came in: by the admin's invitation ('invite-link', 'invite-email',
-- 'invite-google') or by themselves ('google', 'letter'). Empty for those who came before.
ALTER TABLE users ADD COLUMN joined_how TEXT;

-- When the admin shut the account. A blocked member cannot log in, and their sessions end.
-- What they wrote stays where it is.
ALTER TABLE users ADD COLUMN blocked_at INTEGER;
