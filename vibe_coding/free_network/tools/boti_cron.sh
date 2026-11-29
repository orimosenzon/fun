#!/usr/bin/env bash
# Every half hour (crontab): whoever wrote to Boti in a private message and was not answered yet
# gets an answer (tools/boti.mjs answer). With nothing new this is one request to the network.
set -uo pipefail
export LANG=C.UTF-8 LC_ALL=C.UTF-8   # cron starts with no locale; Hebrew needs one
# The system's node is too old for this; the newest one nvm has is used.
NODE_BIN="$(ls -d "$HOME"/.nvm/versions/node/*/bin 2>/dev/null | sort -V | tail -1)"
export PATH="${NODE_BIN:+$NODE_BIN:}/home/ori/.local/bin:/usr/local/bin:/usr/bin:/bin:$PATH"
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
STATE="$HOME/.cache/free_network_boti"
mkdir -p "$STATE"
LOG="$STATE/cron.log"
cd "$DIR"

exec 9>"$STATE/lock"
flock -n 9 || exit 0

OUT="$(node tools/boti.mjs answer 2>&1)" || { echo "===== $(date '+%F %T') failed =====" >>"$LOG"; printf '%s\n' "$OUT" >>"$LOG"; exit 0; }
[ -n "$OUT" ] || exit 0   # the common case: nobody wrote, nothing logged
echo "===== $(date '+%F %T') =====" >>"$LOG"
printf '%s\n' "$OUT" >>"$LOG"
# What a member asked for and Boti cannot do reaches Ori on the desktop, and waits in boti-for-ori.md.
if printf '%s' "$OUT" | grep -q '^FOR_ORI '; then
  export DBUS_SESSION_BUS_ADDRESS="${DBUS_SESSION_BUS_ADDRESS:-unix:path=/run/user/$(id -u)/bus}"
  notify-send -a "הרשת החופשית" -- "בוטי" "$(printf '%s' "$OUT" | sed -n 's/^FOR_ORI //p' | head -3)" 2>>"$LOG" || true
fi
