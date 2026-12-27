#!/usr/bin/env bash
# Weekly Facebook post draft (Sundays, from crontab). See facebook/fb_weekly.py.
# Publishes without approval (Ori, 21/12/2026: "you don't need to ask approval
# for this"), like the daily post. The draft text stays in facebook/drafts/.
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

/usr/bin/env python3 "$DIR/facebook/fb_weekly.py" publish "$TODAY" --headless >>"$LOG" 2>&1 || fail "publish"
# and in one general local group, in rotation (Ori, 27/12/2026); never fails the run
sleep 240
timeout 1200 /usr/bin/env python3 "$DIR/facebook/fb_groups.py" share "$DIR/facebook/drafts/$TODAY.txt" --title "סיכום שבועי $TODAY" --headless >>"$LOG" 2>&1 || true
/usr/bin/env python3 "$DIR/cron_alert.py" ok fb_weekly >>"$LOG" 2>&1
echo "exit: 0 (ok)" >>"$LOG"
