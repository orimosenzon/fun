#!/usr/bin/env bash
# Daily: rebuild the page "ארכיון בית הראשונים בפרדספדיה", the running report
# to Beit Harishonim of everything Pardespedia published from their archive
# catalog (they asked to know, December 2026). See rishonim/report.py.
set -uo pipefail
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$DIR"
LOG="$DIR/rishonim_report_cron.log"
echo "===== $(date '+%Y-%m-%d %H:%M:%S') rishonim_report =====" >>"$LOG"
if /usr/bin/env python3 "$DIR/rishonim/report.py" >>"$LOG" 2>&1; then
  echo "exit: 0 (ok)" >>"$LOG"
  /usr/bin/env python3 "$DIR/cron_alert.py" ok rishonim_report >>"$LOG" 2>&1
else
  echo "exit: FAILED" >>"$LOG"
  /usr/bin/env python3 "$DIR/cron_alert.py" fail rishonim_report "$LOG" >>"$LOG" 2>&1
fi
