-- A group may have a cover picture, as a member's page has: one picture across the top of the
-- group's page, chosen by whoever opened the group. It is kept among the pictures, and whoever
-- may see the group (every member of the network) may see it.
ALTER TABLE network_groups ADD COLUMN cover_id TEXT REFERENCES images (id);
