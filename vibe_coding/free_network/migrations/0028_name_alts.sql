-- The name of a member as written in other languages, so that "@שרי" finds Sarig Sela when
-- tagging. The bot of the network writes it once for every name (NULL: not written yet), and the
-- member can write it by hand instead; a hand-written one is never replaced by the bot. Changing
-- the name starts over.
ALTER TABLE users ADD COLUMN name_alts TEXT;
ALTER TABLE users ADD COLUMN name_alts_by_hand INTEGER NOT NULL DEFAULT 0;
