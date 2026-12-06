#!/usr/bin/env bash
# Unattended refresh of the pardespedia events guide (called from crontab).
# Logs to events_cron.log in this directory so failures are inspectable.
# A failure is also posted to the bot's talk page (once per streak) by
# cron_alert.py, because a silent log let the board go stale for four nights.
set -uo pipefail
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$DIR"
LOG="$DIR/events_cron.log"
echo "===== $(date '+%Y-%m-%d %H:%M:%S') =====" >>"$LOG"
# Retry: on 6/12/2026 the wiki was down ~22:00-01:00 and the single 00:01 run
# failed at login, leaving the board stale all morning. Up to 4 attempts,
# 30 minutes apart, ride out an outage of that size.
for attempt in 1 2 3 4; do
  /usr/bin/env python3 "$DIR/update_events.py" "$@" >>"$LOG" 2>&1
  rc=$?
  [ $rc -eq 0 ] && break
  [ $attempt -lt 4 ] && { echo "attempt $attempt failed (rc=$rc), retrying in 30m" >>"$LOG"; sleep 1800; }
done
if [ $rc -eq 0 ]; then
  echo "exit: 0 (ok)" >>"$LOG"
  /usr/bin/env python3 "$DIR/cron_alert.py" ok events >>"$LOG" 2>&1
else
  echo "exit: $rc (FAILED)" >>"$LOG"
  /usr/bin/env python3 "$DIR/cron_alert.py" fail events "$LOG" >>"$LOG" 2>&1
fi
exit $rc
