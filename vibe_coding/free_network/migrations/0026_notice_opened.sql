-- When the member went into what a notice tells of: they pressed it, or opened the post it is
-- about. Until then the notices page shows it as not yet opened. Seeing the page itself only
-- resets the count on the bell (users.notices_seen_at), it does not open anything.
ALTER TABLE notices ADD COLUMN opened_at INTEGER;
-- What was seen before this existed starts as opened, so nobody meets a page that is all new.
UPDATE notices SET opened_at = at WHERE at <= (SELECT notices_seen_at FROM users WHERE users.id = notices.user_id);
CREATE INDEX notices_unopened ON notices (user_id, post_id) WHERE opened_at IS NULL;
