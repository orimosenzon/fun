#!/usr/bin/env bash
# Nightly read of Facebook events for the culture board (23:15, before the
# board's own update at 00:01). See facebook/fb_events.py. The board reads
# only the cache this writes, so a failure here leaves the board working with
# yesterday's Facebook events; the alert goes to the bot's talk page.
set -uo pipefail
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$DIR"
LOG="$DIR/fb_events_cron.log"
echo "===== $(date '+%Y-%m-%d %H:%M:%S') fb_events =====" >>"$LOG"
timeout 3000 /usr/bin/env python3 "$DIR/facebook/fb_events.py" >>"$LOG" 2>&1
rc=$?
if [ $rc -eq 0 ]; then
  echo "exit: 0 (ok)" >>"$LOG"
  /usr/bin/env python3 "$DIR/cron_alert.py" ok fb_events >>"$LOG" 2>&1
else
  echo "exit: $rc (FAILED; 3 = Facebook checkpoint/warning, needs a person)" >>"$LOG"
  /usr/bin/env python3 "$DIR/cron_alert.py" fail fb_events "$LOG" >>"$LOG" 2>&1
fi
exit $rc
