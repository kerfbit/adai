# `roku-metrics-app` — Source File Reference

- **Files:** [`roku-metrics-app/manifest`](../../../../roku-metrics-app/manifest) (11 lines), [`source/main.brs`](../../../../roku-metrics-app/source/main.brs) (20), [`source/logic/clock.brs`](../../../../roku-metrics-app/source/logic/clock.brs) (17), [`components/MainScene.xml`](../../../../roku-metrics-app/components/MainScene.xml) (20), [`components/MainScene.brs`](../../../../roku-metrics-app/components/MainScene.brs) (24), [`images/`](../../../../roku-metrics-app/images/) (three PNGs); packaging and install: [`deploy.sh`](../../../../roku-metrics-app/deploy.sh) (102), [`roku_target.sh`](../../../../roku-metrics-app/roku_target.sh) (3); [`tools/make_images.py`](../../../../roku-metrics-app/tools/make_images.py) (82)
- **Built into:** nothing in CMake. It is a Roku SceneGraph app: a zip of `manifest`, `source/`, `components/` and `images/`, installed in developer mode by `deploy.sh` (§4)
- **Status tags:** `main.brs`, `logic/clock.brs`, `MainScene.brs` all `experimental` 0.1.0 (in the file status standard's scope since TD-608: `roku-metrics-app/source/**/*.brs`, `components/*.brs`)
- **Tests:** [`tests/scripts/roku_deploy_test.sh`](../../../../tests/scripts/roku_deploy_test.sh) → ctest `ScriptsTests_roku_deploy_test` (15 cases, 48 checks: `deploy.sh` and `roku_target.sh` against a stub `curl`); [`tests/scripts/test_roku_app_folder.py`](../../../../tests/scripts/test_roku_app_folder.py) → ctest `ScriptsTests_roku_app_folder` (9 tests: the manifest, image sizes, components and the scripts they load, and git hygiene); [`tests/scripts/test_check_file_status.py`](../../../../tests/scripts/test_check_file_status.py) covers the `.brs` scope and the `'` comment header. Off the device (TD-609, ctest when `npm ci` has been run in `tests/roku/`, else skipped): `RokuBrsTests_shared_fixtures` runs `logic/` against the [shared dashboard fixtures](../../../../tests/fixtures/metrics_dashboard/) with the pinned `brs-cli` (`clockText` today; the ten other helpers are listed as pending until ported), `RokuTests_bsc` checks the whole app with the pinned `bsc`, and `RokuTests_runner` (9) tests the runner itself ([`tests/roku/`](../../../../tests/roku/))
- **User guide:** [roku-metrics-app/README.md](../../../../roku-metrics-app/README.md)
- **Plan:** [roku_metrics_app_plan.md](../../../proposals/roku_metrics_app_plan.md) (TD-608 to TD-615)
- **Server side:** [TrainingMetricsAPI](TrainingMetricsAPI.md); the Tizen app this ports is traced in [TizenMetricsApp.md](TizenMetricsApp.md)
- **Last traced against the code:** 2026-12-22 (the folder's first files, TD-608, installed on the owner's Roku the same day; off-device tests, TD-609)

> Code-traced reference. **Checked on a Roku** (December 22, 2026): the owner ran `deploy.sh` against the 55R6A5R (Roku OS 16.0.4);
> it installed (`Install Success`), launched over ECP, and the TV showed the title and the clock correctly. Nothing else on the
> device has been tried yet. Off the device, `bsc` checks every file and `clockText()` runs against the shared fixtures (TD-609).

---

## 1. What this app is

The Roku port of the Tizen training dashboard ([TizenMetricsApp.md](TizenMetricsApp.md)). A Roku has no browser engine,
so it is written in BrightScript with SceneGraph components, not HTML and JavaScript ([plan §2](../../../proposals/roku_metrics_app_plan.md#2-why-this-is-a-port-not-a-copy)).
Today (TD-608) it is the skeleton: one scene with the title, a clock and a placeholder line. Polling, the cards, the
overlays, the chart and the gauges come with TD-610 to TD-614.

---

## 2. Startup (`manifest`, `source/main.brs`)

**`manifest`:** title `ADAI Training Metrics`, version 0.1.0 (`major_version`/`minor_version`/`build_version`), the focused
channel icons `pkg:/images/icon_focus_fhd.png` (540×405) and `icon_focus_hd.png` (290×218), the splash
`splash_fhd.png` (1920×1080) on `#0D1117` for at least 1000 ms, and `ui_resolutions=fhd`, so every coordinate in the
components is in a 1920×1080 space. The images use the Tizen app's colours; `tools/make_images.py` draws them with Pillow
and the DejaVu fonts (they are committed, so it only runs to change them; it isn't packaged).

**`Main()`** creates an `roSGScreen` with a message port, creates the `MainScene` scene, shows it, and waits on the port
until an `roSGScreenEvent` reports the screen closed, then returns, which ends the app.

---

## 3. The scene (`components/MainScene.xml`, `MainScene.brs`, `source/logic/clock.brs`)

`MainScene` extends `Scene` and loads two scripts: its own `MainScene.brs` and `pkg:/source/logic/clock.brs`. Its children:
a full-screen `Rectangle` in `0x0D1117FF` (the Tizen `--bg`), the title `ADAI TRAINING METRICS` at (96, 56) in
`font:LargeBoldSystemFont` and `#E6EDF3`, the clock right-aligned in a 400 px label at (1424, 64), a centred placeholder
line, `Dashboard coming soon`, at y 500, and a repeating 1 s `Timer`.

**`init()`** finds the clock label and the timer, observes the timer's `fire` field with `updateClock()`, sets the clock
once and starts the timer. **`updateClock()`** takes an `roDateTime`, converts it to local time, and sets the label to
`clockText(hours, minutes, seconds)`.

**`clockText()`** (`logic/clock.brs`) returns `HH:MM:SS`, each part zero-padded to two digits by `pad2()`, the format of
the Tizen app's clock. It is the first file in `source/logic/`, the folder for pure BrightScript (no SceneGraph calls) that
TD-609's off-device tests run (`clockText()` against the shared `clock_text.json` fixture); a component reaches it through a `<script>` element.

**Keys.** `onKeyEvent()` returns `false` for every key, so Back on this scene isn't handled and leaves the app, which is
the plan's key map for the bare dashboard ([plan §5](../../../proposals/roku_metrics_app_plan.md#5-the-remote)).

---

## 4. Packaging and installing (`deploy.sh`, `roku_target.sh`)

A Roku in developer mode installs an unsigned zip with the `manifest` at its root through a web installer on port 80. Only
one sideloaded app is held; installing another replaces it. All of this is **tested** against a stub `curl` unless noted.

**`roku_target.sh`** sets `ROKU_IP` to `192.168.1.35` (the owner's Roku Plus Series 55R6A5R, Roku OS 16.0.4) unless the
environment already has one. `deploy.sh` sources it.

**`deploy.sh [--no-launch]`** runs under `set -euo pipefail`:
1. Options: `--no-launch`, `-h`/`--help` (prints the header); anything else exits 2 before any request.
2. **The password:** `ROKU_DEV_PASSWORD` if set, else the first line of `.roku_dev_password` beside the script, with `\r`
   and `\n` removed. A password file with any group or other permission bit set is refused (exit 2, with the `chmod 600`
   to run). With neither, it exits 2 and says where to put one.
3. **Package:** `zip -q -r -X` of `manifest`, `source/`, `components/` and `images/` (`.DS_Store` excluded) into
   `$ADAI_ROKU_STAGE_DIR/adai-roku.zip` (default `/tmp/adai-roku-stage`), removing the previous zip first. Nothing else in
   the folder, the password file included, can reach the package. **Tested:** the zip's file list equals those four paths'
   files.
4. **Install:** `curl -sS -m 120 --digest --config - -F mysubmit=Install -F archive=@<zip> -w '\n%{http_code}'
   http://$ROKU_IP/plugin_install`, with `user = "rokudev:<password>"` written to curl's standard input, the password's
   backslashes and double quotes escaped for curl's config syntax. The password never appears in curl's arguments (where
   other users could see it in the process list) or in the output, and the variables holding it are unset after the
   request. **Tested**, including a password with a quote, a backslash and a space.
5. **The reply:** a curl failure (unreachable) exits 1 naming the address; HTTP 401 exits 1 as a refused password. Otherwise
   it takes the installer page's message, the first of `Install Success`, `Identical to previous version…`,
   `Install Failure…` or `…failed…`. Only HTTP 200 with `Install Success` or `Identical to previous version` counts as
   installed; anything else exits 1 with the message. `Install Success` is confirmed from the owner's TV; the other
   phrases are Roku's documented ones, not yet seen from it.
6. **Launch** (unless `--no-launch`): `POST http://$ROKU_IP:8060/launch/dev`. A 200 or 204 prints `Launched.`; any other
   answer explains that the TV's "Control by mobile apps" setting is probably limited and that the app can be opened from
   the Home screen, and still exits 0, since the install worked. The owner's TV reports ECP in `limited` mode and accepted `launch/dev` in it
   (`Launched.`, December 22, 2026).

---

## 5. Known gaps

| Gap | Where | Tracked |
|---|---|---|
| Only the install, the launch and the skeleton's screen have been seen on the Roku; the installer's failure phrases are unconfirmed | `deploy.sh` | TD-615 |
| The dashboard itself: settings, polling, cards, overlays, chart, gauges, sample quality | — | TD-610 to TD-614 |
| `deploy.sh` doesn't check that `zip` and `unzip` are installed; `set -e` stops it with the shell's own error if they aren't | `deploy.sh` | — (cosmetic) |

---

## 6. History

- **2026-12-22 — TD-608:** the folder's first files: the manifest, images, `main.brs`, `MainScene`, `logic/clock.brs`,
  `deploy.sh`, `roku_target.sh` and the README; `.gitignore` covers `.roku_dev_password` and any zip under the folder; the
  file status standard and the reference-doc rule in `CLAUDE.md` cover the folder. Tests first: `roku_deploy_test.sh`
  failed 38 of 48 checks and `test_roku_app_folder.py` 8 of 9 tests before the files existed. The deploy test also found a
  bash quoting bug while it was being written: an apostrophe inside a `${var:-…}` default in a double-quoted string turned
  the rest of the script into a string, so it stopped after the install without launching or printing the result.
- **2026-12-22 — TD-608 closed:** the owner's first install. `deploy.sh` refused the new password file at mode 644 (as
  designed), then, at 600, packaged 8 files, printed `Install Success` and `Launched.`; the TV showed the title and clock
  correctly. ECP's `limited` mode accepts `launch/dev`.
- **2026-12-22 — TD-609:** off-device tests. `tests/roku/` runs BrightScript test files against `source/logic/` with
  the pinned `brs-cli` and checks the app with the pinned `bsc`; the shared dashboard fixtures hold `clockText()` to the
  Tizen app's clock. Tests first: the runner's self-tests failed 7 of 7 and then 2 more for `run_bsc.js`, before either existed.
