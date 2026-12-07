#!/usr/bin/env bash
# Weekly Facebook post draft (Sundays, from crontab). See facebook/fb_weekly.py.
# Nothing here publishes: the draft goes to the bot's talk page for Ori's
# approval, and only `fb_weekly.py publish` posts it.
set -uo pipefail
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$DIR"
LOG="$DIR/fb_weekly_cron.log"
CLAUDE="${CLAUDE_BIN:-/home/ori/.local/bin/claude}"
TODAY="$(date +%F)"
TXT="$DIR/facebook/drafts/$TODAY.txt"

echo "===== $(date '+%Y-%m-%d %H:%M:%S') fb_weekly =====" >>"$LOG"

fail() { echo "FAILED: $1" >>"$LOG"; /usr/bin/env python3 "$DIR/cron_alert.py" fail fb_weekly "$LOG" >>"$LOG" 2>&1; exit 1; }

[ -s "$TXT" ] && { echo "draft for $TODAY already exists; nothing to do." >>"$LOG"; exit 0; }

OUT="$(/usr/bin/env python3 "$DIR/facebook/fb_weekly.py" gather 2>>"$LOG")" || fail "gather"
printf '%s\n' "$OUT" >>"$LOG"
DATA="$(printf '%s\n' "$OUT" | sed -n 's/^DATA=//p' | tail -1)"
[ -n "$DATA" ] || fail "no data file"

PROMPT="$(cat "$DIR/facebook/weekly_prompt.txt")

קובץ הנתונים: $DATA
קובץ הפלט: $TXT"
"$CLAUDE" -p "$PROMPT" \
  --model opus \
  --permission-mode acceptEdits \
  --allowedTools "Read,Write" \
  --max-budget-usd 1.00 \
  --no-session-persistence \
  >>"$LOG" 2>&1 || fail "draft agent"
[ -s "$TXT" ] || fail "agent wrote no draft"

# no em/en dash as punctuation (Ori's rule): fix rather than fail
sed -i 's/ — /, /g; s/ – /, /g; s/—/, /g' "$TXT"

/usr/bin/env python3 "$DIR/facebook/fb_weekly.py" notify "$TODAY" >>"$LOG" 2>&1 || fail "notify"
/usr/bin/env python3 "$DIR/cron_alert.py" ok fb_weekly >>"$LOG" 2>&1
echo "exit: 0 (ok)" >>"$LOG"
