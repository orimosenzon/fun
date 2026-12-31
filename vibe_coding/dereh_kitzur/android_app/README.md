# דרך קיצור לאנדרואיד

The Android app is a Capacitor shell around the web app. It does not carry its
own copy of `web/`: it loads the live site from GitHub Pages
(`capacitor.config.json` → `server.url`), so every push reaches installed apps
at once. Only a change on the native side needs a new APK.

What the app adds over the site (all of it in `web/native.js`, a no-op in a
browser):

- **Walk recording with the screen off.** A native watcher
  (`@capacitor-community/background-geolocation`) runs as a foreground service
  behind a "דרך קיצור מקליטה שביל" notification. The site cannot do this,
  because a locked screen stops a page from receiving GPS.
- **Precise location asked by the app itself**, so Android's own dialog
  offers "precise" by default. In Chrome the choice belongs to Chrome, and
  "approximate" there broke walk recording (11/10/2026).
- **The back button** closes whatever is open, the way Escape does. During a
  recording it only moves the app to the background. From the bare map it
  goes Home.
- Full screen, its own icon, an offline page (`www/offline.html`).

## Building

Needs JDK 21 (`~/.jdks/jdk-21*`, picked up by the script) and the Android SDK
at `~/android-sdk` (`android/local.properties`).

    npm install
    ./build.sh          # the real app, loads the live site
    ./build.sh dev      # loads http://127.0.0.1:8790 to try unpushed web changes

    ./build.sh release  # signed, for handing out: derech-kitzur.apk

The release key is `~/.android/derech-kitzur-release.jks`, its passwords in
`~/.android/derech-kitzur-release.properties` (made 2/11/2026, outside the
repo). Every APK handed out must be signed with it, or phones refuse it as an
update; losing it means everyone uninstalls and reinstalls. Keep a backup.

People download the release APK from the GitHub release `dk-android` of
`orimosenzon/fun`, always at the same address (`setup.html` links to it):
https://github.com/orimosenzon/fun/releases/download/dk-android/derech-kitzur.apk
A new build replaces the file there:
`gh release upload dk-android derech-kitzur.apk --clobber -R orimosenzon/fun`.
Bump `versionCode` in `android/app/build.gradle` first, or Android will not
offer it as an update.

The debug APK is at `android/app/build/outputs/apk/debug/app-debug.apk`. Install
with `adb install -r <apk>`, or copy it to the phone and open it.

`python3 make_icons.py` redraws the launcher icons and splash from
`icon-app.png`, which `../build_icons.py` draws: the site's icon with the
colours turned round (gold ground, green line), so that the app and a
home-screen shortcut to the site can be told apart on one phone.

## Testing on the emulator

An AVD named `dk_test` (Pixel 6, Android 15) is set up:

    ~/android-sdk/emulator/emulator -avd dk_test -no-window -no-audio -gpu swiftshader_indirect
    adb reverse tcp:8790 tcp:8790          # for a dev build
    adb emu geo fix <lng> <lat>            # move the fake GPS

Debug builds expose the WebView to DevTools (`chrome://inspect`, or
`adb forward tcp:9333 localabstract:webview_devtools_remote_<pid>` and raw
CDP). Playwright's `connect_over_cdp` does not work against a WebView.

## The iPhone app

`ios/` (14/12/2026) is the same shell for the iPhone: it loads the same live
site, and `web/native.js` talks to it by the same names. The native side is
five Swift files in `ios/App/App/`:

- `WalkLocationPlugin.swift`: the GPS with the screen off. Our own, under the
  name `BackgroundGeolocation`, because the package Android uses does not build
  for iOS next to Capacitor 8 and answers `checkPermissions` with nothing.
  Asks only for "while using the app"; iOS shows its blue mark meanwhile.
- `DkLog.swift`, `DkLogPlugin.swift`, `StillAlarm.swift`: twins of the Java ones.
- `MainViewController.swift`: registers them, and holds the self test.

`@capacitor/ios` is pinned to the version of `@capacitor/android`; raise them
together. Icon: `../build_icons.py`. Opening screen: `make_icons.py`.

It builds only on a Mac, so GitHub does it: `.github/workflows/dereh-kitzur-ios.yml`
at the top of the repo, on every push that touches `ios/`. It runs the app in a
simulator, walks it along a line, sends it to the background, and fails unless
the page went on hearing the GPS. The run's artifact holds a screenshot, the
walk log and `derech-kitzur-unsigned.ipa`.

An iPhone does not install an unsigned file. To hand the app out:

1. Join the Apple Developer Program (99 dollars a year).
2. App Store Connect: new app, bundle id `il.derechkitzur.app`.
3. Users and Access → Integrations → a Team API key with the Admin role.
4. Repo secrets: `APPLE_TEAM_ID`, `ASC_KEY_ID`, `ASC_ISSUER_ID`, `ASC_KEY_P8`
   (the whole .p8 file).
5. Run the workflow by hand with `testflight` ticked, then make a public link
   in TestFlight. A build there lasts 90 days.

The App Store itself also wants a privacy policy, and may turn down an app that
only shows a website (guideline 4.2); recording with the screen off is the
answer to that.

## Not done yet

- Opening GPX/KML files from WhatsApp straight into the app.
- Google Play: everything to submit is in `store/` (texts, graphics, the
  answers to Google's forms, the location video); `./build.sh play` builds the
  bundle. Waiting for a developer account and the closed test (12 testers × 14
  days for a new personal account).
