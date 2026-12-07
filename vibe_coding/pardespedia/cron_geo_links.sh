#!/usr/bin/env bash
# Weekly: link street addresses in new/edited articles to Google Maps
# ({{מפה}}, Ori's request of 7/12/2026). See geo_links.py. Idempotent.
set -uo pipefail
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$DIR"
LOG="$DIR/geo_links_cron.log"
echo "===== $(date '+%Y-%m-%d %H:%M:%S') geo_links =====" >>"$LOG"
if /usr/bin/env python3 "$DIR/geo_links.py" >>"$LOG" 2>&1; then
  echo "exit: 0 (ok)" >>"$LOG"
  /usr/bin/env python3 "$DIR/cron_alert.py" ok geo_links >>"$LOG" 2>&1
else
  echo "exit: FAILED" >>"$LOG"
  /usr/bin/env python3 "$DIR/cron_alert.py" fail geo_links "$LOG" >>"$LOG" 2>&1
fi
