#!/usr/bin/env bash
# Build the Android app.
#
#   ./build.sh            the real thing: loads the live site from GitHub Pages
#   ./build.sh dev        loads http://127.0.0.1:8790/index.html instead, for
#                         trying web changes on a phone or the emulator before
#                         they are pushed (127.0.0.1 and not localhost: Capacitor
#                         keeps that name for itself). Serve web/ there and
#                         forward the port:
#                           python3 -m http.server 8790 -d ../web
#                           adb reverse tcp:8790 tcp:8790
#
#   ./build.sh release    signed APK, for handing out (derech-kitzur.apk)
#   ./build.sh play       signed bundle, for Google Play (derech-kitzur.aab)
#
# The APK lands in android/app/build/outputs/apk/debug/app-debug.apk.
set -euo pipefail
cd "$(dirname "$0")"

export JAVA_HOME="${JAVA_HOME_21:-$(ls -d "$HOME"/.jdks/jdk-21* | head -1)}"
npx cap sync android >/dev/null

if [ "${1:-}" = "dev" ]; then
  # Only the copy inside the APK is changed; capacitor.config.json stays the
  # real one, and the next plain build puts the live URL back.
  python3 - <<'EOF'
import json, pathlib
p = pathlib.Path('android/app/src/main/assets/capacitor.config.json')
c = json.loads(p.read_text())
c['server']['url'] = 'http://127.0.0.1:8790/index.html?src=app'
c['server']['cleartext'] = True
p.write_text(json.dumps(c, ensure_ascii=False, indent=2))
EOF
  echo "dev build: loads http://127.0.0.1:8790"
fi

if [ "${1:-}" = "release" ]; then
  # Signed with ~/.android/derech-kitzur-release.jks; this is the APK people
  # download (setup.html links to it on the GitHub release "dk-android").
  (cd android && ./gradlew assembleRelease -q 2>&1 | grep -v '^Note:' || true)
  cp android/app/build/outputs/apk/release/app-release.apk derech-kitzur.apk
  ls -la derech-kitzur.apk
  exit
fi

if [ "${1:-}" = "play" ]; then
  # Signed with the same key as the APK. In Play Console, choose to give Google
  # this key (store/README.md), or phones that have the APK cannot update.
  (cd android && ./gradlew bundleRelease -q 2>&1 | grep -v '^Note:' || true)
  cp android/app/build/outputs/bundle/release/app-release.aab derech-kitzur.aab
  ls -la derech-kitzur.aab
  exit
fi

(cd android && ./gradlew assembleDebug -q 2>&1 | grep -v '^Note:' || true)
ls -la android/app/build/outputs/apk/debug/app-debug.apk
