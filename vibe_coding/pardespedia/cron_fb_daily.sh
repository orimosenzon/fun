#!/usr/bin/env bash
# Daily Facebook work (17:00, Ori's request of 7/12/2026):
#  1. the daily post about one Pardespedia article (facebook/fb_daily.py),
#     published without approval; Ori left the policy to Claude, and the
#     guards live in fb_daily.py and facebook/daily_prompt.txt
#  2. confirm pending friend requests (facebook/fb_friends.py, up to 40 a day)
# A failure posts once to the bot's talk page through cron_alert.py.
set -uo pipefail
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$DIR"
LOG="$DIR/fb_daily_cron.log"
echo "===== $(date '+%Y-%m-%d %H:%M:%S') fb_daily =====" >>"$LOG"

timeout 3600 /usr/bin/env python3 "$DIR/facebook/fb_daily.py" run >>"$LOG" 2>&1
rc_post=$?
timeout 900 /usr/bin/env python3 "$DIR/facebook/fb_friends.py" >>"$LOG" 2>&1
rc_friends=$?

if [ $rc_post -eq 0 ] && [ $rc_friends -eq 0 ]; then
  echo "exit: 0 (ok)" >>"$LOG"
  /usr/bin/env python3 "$DIR/cron_alert.py" ok fb_daily >>"$LOG" 2>&1
else
  echo "exit: post=$rc_post friends=$rc_friends (FAILED; 3 = Facebook checkpoint/warning)" >>"$LOG"
  /usr/bin/env python3 "$DIR/cron_alert.py" fail fb_daily "$LOG" >>"$LOG" 2>&1
fi
