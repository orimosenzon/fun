#!/usr/bin/env bash
# Answer comments on our Facebook posts (Ori, 23/12/2026: every comment gets an
# answer, now and from then on). See facebook/fb_comments.py.
# Several times a day; skips a run if another Facebook script holds the
# Chrome profile, since two at once lock it.
set -uo pipefail
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$DIR"
LOG="$DIR/fb_comments_cron.log"
echo "===== $(date '+%Y-%m-%d %H:%M:%S') fb_comments =====" >>"$LOG"

if pgrep -f "pardespedia/fb_profile" >/dev/null; then
  echo "the Facebook profile is in use; skipping this run" >>"$LOG"
  exit 0
fi

timeout 2700 /usr/bin/python3 "$DIR/facebook/fb_comments.py" run --headless >>"$LOG" 2>&1
rc=$?
if [ $rc -eq 0 ]; then
  echo "exit: 0 (ok)" >>"$LOG"
  /usr/bin/env python3 "$DIR/cron_alert.py" ok fb_comments >>"$LOG" 2>&1
else
  echo "exit: $rc (FAILED; 3 = Facebook checkpoint or logged out)" >>"$LOG"
  /usr/bin/env python3 "$DIR/cron_alert.py" fail fb_comments "$LOG" >>"$LOG" 2>&1
fi
