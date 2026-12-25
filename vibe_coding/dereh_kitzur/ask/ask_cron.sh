#!/usr/bin/env bash
# Started by the watcher (ask.py watch, the systemd user service dk-ask) within seconds of a message, and
# every 10 minutes by the crontab as a backup: messages from "שיחה עם קלוד" in the Derech Kitzur app.
#
# Two channels, never mixed in one run, each with its own continuing Claude session:
#
#   owner   Ori. Claude runs as in Ori's own sessions: may change the app, commit, push and deploy.
#   editor  Yoav. Claude answers anything about Derech Kitzur and can change nothing. That is enforced
#           here, not only asked in the prompt: --restricted takes away Bash and every writing tool and
#           confines reading to the project folder; --strict-mcp-config leaves out Ori's connectors
#           (mail, calendar, drive); the working folder is outside the repo, so none of Ori's memory or
#           instructions load.
#
# The agent gives its answers as structured output (--json-schema) and ask.py posts them.
set -uo pipefail
export LANG=C.UTF-8 LC_ALL=C.UTF-8
export PATH="/home/ori/.nvm/versions/node/v24.13.1/bin:/home/ori/.local/bin:/usr/local/bin:/usr/bin:/bin:$PATH"
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
APP="$(dirname "$DIR")"                       # dereh_kitzur/
STATE="$HOME/.cache/derech_kitzur_ask"
mkdir -p "$STATE/editor_ws"
LOG="$STATE/cron.log"
CLAUDE="${CLAUDE_BIN:-/home/ori/.local/bin/claude}"
SESSION_HOURS=6
SCHEMA='{"type":"object","properties":{"answers":{"type":"array","items":{"type":"object","properties":{"id":{"type":"string"},"status":{"type":"string","enum":["done","question"]},"text":{"type":"string"}},"required":["id","status","text"]}}},"required":["answers"]}'

notify() {
  export DBUS_SESSION_BUS_ADDRESS="${DBUS_SESSION_BUS_ADDRESS:-unix:path=/run/user/$(id -u)/bus}"
  notify-send -a "דרך קיצור" -- "שיחה עם קלוד" "$1" 2>>"$LOG" || true
}

exec 9>"$STATE/lock"
flock -n 9 || { echo "$(date '+%F %T') previous run still going" >>"$LOG"; exit 0; }

run_role() {   # run_role owner|editor
  local ROLE="$1"
  local COUNT PENDING IDS MSG SESSION_FILE OUT SID
  COUNT="$(python3 "$DIR/ask.py" count "$ROLE" 2>>"$LOG" | sed -n 's/^COUNT=//p')"
  [ "${COUNT:-0}" -gt 0 ] || return 0
  echo "===== $(date '+%F %T') $ROLE: $COUNT new =====" >>"$LOG"
  PENDING="$(python3 "$DIR/ask.py" pending "$ROLE" 2>>"$LOG")" || { echo "could not read the messages" >>"$LOG"; return 0; }
  IDS="$(printf '%s' "$PENDING" | python3 -c 'import json,sys; print(" ".join(m["id"] for m in json.load(sys.stdin)))')"
  [ -n "$IDS" ] || return 0
  python3 "$DIR/ask.py" status $IDS --to working >>"$LOG" 2>&1

  # A fresh copy of the live dataset, fetched here rather than by the agent: trails.json is bigger than
  # what WebFetch returns whole, and the editor's agent has no other way to download it.
  mkdir -p "$STATE/editor_ws/live"
  for f in trails places pending media; do
    curl -sf "https://raw.githubusercontent.com/orimosenzon/derech-kitzur-data/main/data/$f.json?t=$(date +%s)" \
      -o "$STATE/editor_ws/live/$f.json.tmp" && mv "$STATE/editor_ws/live/$f.json.tmp" "$STATE/editor_ws/live/$f.json"
  done

  MSG="הודעות חדשות משיחה עם קלוד באפליקציית דרך קיצור (JSON). ענה על כל אחת לפי ההנחיות, והחזר את התשובות במבנה המבוקש.

\`\`\`json
$PENDING
\`\`\`"
  SESSION_FILE="$STATE/session_$ROLE"

  agent() {   # agent <flags that choose the session>
    if [ "$ROLE" = owner ]; then
      ( cd "$APP" && timeout 60m "$CLAUDE" -p "$MSG" \
          --model opus \
          --permission-mode bypassPermissions \
          --disallowedTools "Bash(git push --force*)" "Bash(git push -f*)" "Bash(git reset --hard*)" "Bash(rm -rf*)" \
          --add-dir "$STATE" \
          --max-budget-usd 10.00 \
          --output-format json --json-schema "$SCHEMA" \
          --append-system-prompt "$(cat "$DIR/prompt_owner.md")" \
          "$@" 2>>"$LOG" )
    else
      ( cd "$STATE/editor_ws" && timeout 30m "$CLAUDE" -p "$MSG" \
          --model opus \
          --restricted --strict-mcp-config \
          --tools "Read,Grep,Glob,WebFetch,WebSearch" \
          --allowedTools "Read,Grep,Glob,WebFetch,WebSearch" \
          --permission-mode dontAsk \
          --add-dir "$APP" \
          --max-budget-usd 3.00 \
          --output-format json --json-schema "$SCHEMA" \
          --append-system-prompt "$(cat "$DIR/prompt_editor.md")" \
          "$@" 2>>"$LOG" )
    fi
  }

  OUT=""
  if [ -s "$SESSION_FILE" ] && [ -z "$(find "$SESSION_FILE" -mmin +$((SESSION_HOURS * 60)))" ]; then
    OUT="$(agent --resume "$(cat "$SESSION_FILE")")" || OUT=""
    [ -n "$OUT" ] && echo "resumed session $(cat "$SESSION_FILE")" >>"$LOG" || echo "could not resume, starting a new session" >>"$LOG"
  fi
  if [ -z "$OUT" ]; then
    SID="$(python3 -c 'import uuid; print(uuid.uuid4())')"
    echo "$SID" >"$SESSION_FILE"
    OUT="$(agent --session-id "$SID")" || echo "agent failed (exit $?)" >>"$LOG"
    echo "new session $SID" >>"$LOG"
  fi
  if [ -n "$OUT" ]; then
    printf '%s' "$OUT" | python3 "$DIR/ask.py" answer "$ROLE" >>"$LOG" 2>&1
    printf '%s' "$OUT" | python3 -c 'import json,sys
try: d=json.load(sys.stdin)
except ValueError: sys.exit(0)
sid=d.get("session_id")
if sid: open(sys.argv[1],"w").write(sid)' "$SESSION_FILE"
    touch "$SESSION_FILE"
  fi

  local RELEASED
  RELEASED="$(python3 "$DIR/ask.py" release $IDS 2>>"$LOG")"
  printf '%s\n' "$RELEASED" >>"$LOG"
  if printf '%s' "$RELEASED" | grep -q STUCK; then
    notify "הודעה ב-$ROLE נתקעה פעמיים. הלוג: $LOG"
  elif [ "$ROLE" = editor ]; then
    notify "יואב כתב לקלוד, וקיבל תשובה. python3 $DIR/ask.py all"
  fi
}

run_role owner
run_role editor
echo "exit: 0 (ok)" >>"$LOG"
