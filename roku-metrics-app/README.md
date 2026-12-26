# ADAI Training Metrics for Roku

The training dashboard of [`tizen-metrics-app/`](../tizen-metrics-app/) for a Roku TV: a read-only view of one
`metrics_api_server` session, driven by the remote. A Roku has no browser, so this is a BrightScript and SceneGraph
rewrite, not a copy. The plan is [roku_metrics_app_plan.md](../docs/proposals/roku_metrics_app_plan.md), and the
code is traced in [RokuMetricsApp.md](../docs/development/reference/source/RokuMetricsApp.md).

**Status (December 22, 2026):** it installs on the Roku (TD-608, checked on the owner's 55R6A5R), polls a
`metrics_api_server` session the way the Tizen app does (TD-610), and shows the Tizen dashboard's header and three
columns of cards in both layouts, chatbot and world model, with focus and the key map below (TD-611), and the session
picker and Settings (TD-612). With no session chosen it opens the picker, listing the sessions on the default server
`192.168.1.16:8081`; `*` changes the server. The loss chart and the three dial gauges are in (TD-613), and the
Sample Quality card and its lowest-scoring pairs (TD-614), so every Tizen dashboard feature is here. While it's open it also keeps the TV's screensaver
from starting, by reporting activity to the TV every 30 seconds. That also stops the TV's power-saving switch-off (checked
overnight on the owner's TV), so the TV stays on until you leave the app or switch it off. Every screen has been checked on
the owner's TV (TD-615's walk, December 23, 2026). [ROKU_INSTALL_GUIDE.md](ROKU_INSTALL_GUIDE.md) covers installing and the
walk-through that checks every view on the TV.

On a world-model (LeJEPA) session, Best Epoch stays `0`, as on the Tizen app: it comes from the lowest validation loss,
and such a training pass has no validation split, so 0 means none recorded, not the first epoch.

## The remote

A Roku remote has no colour keys, so the Tizen app's Blue, Green and Yellow moved:

| Key | Does | Tizen key |
|---|---|---|
| Arrows | Move between cards | Arrows |
| `*` (Options) | Settings, from the dashboard or the picker | Blue |
| Play/Pause | Refresh now (the picker's list when it's open) | Green |
| Rewind | The session picker | Yellow |
| Fast-forward | Switch the chart between epochs and samples (saved) | Settings only |
| In the picker: arrows, OK | Move between sessions; watch the one focused | Arrows, OK |
| In Settings: arrows, OK | Up/Down between rows; Left/Right or OK change a choice; OK on Server or Port opens the keyboard | Arrows, OK |
| OK on Session Totals | The session picker | OK |
| OK on Sample Quality | The lowest-scoring pairs (Up/Down to scroll) | OK |
| Back | Close an overlay (the picker only once a session is chosen); on the dashboard, leave the app | Back / Exit |

## Files

| Path | What it is |
|---|---|
| `manifest` | Roku's app manifest: title, version, icons, splash, `ui_resolutions=fhd` |
| `source/main.brs` | Entry point: creates the screen and `MainScene` |
| `source/logic/` | Pure BrightScript (no SceneGraph), run by the off-device tests: the clock, number formatting, settings, display rules, the poller, one poll's requests, the dashboard's cards, layout, focus and key map, the picker's and Settings' rules, the chart's and gauges' geometry, and sample quality |
| `components/` | SceneGraph components: `MainScene` (the screen, the poll loop and the remote), `MetricCard` (one card), `Gauge`, `LossChart`, `SessionPicker` and `SessionRow` (the picker), `SettingsDialog`, `LowestPairsPanel` and `PairRow` (the pairs), and `MetricsTask` (the HTTP requests) |
| `images/` | Channel icons (540×405, 290×218) and splash (1920×1080), drawn by `tools/make_images.py` |
| `deploy.sh` | Packages the app and installs it on the Roku (below) |
| `roku_target.sh` | The Roku's address, `192.168.1.35` by default |
| `tools/test_server.sh` | A throwaway `metrics_api_server` with test sessions, for checking the app on the TV (TD-615) |
| `tools/ecp_walk.py` | Walks the app on the TV over ECP and checks what its screen shows, asking only what text can't show (TD-615, TD-619; [ROKU_INSTALL_GUIDE.md](ROKU_INSTALL_GUIDE.md) §5) |
| `ROKU_INSTALL_GUIDE.md` | Installing, pointing it at a server, the walk-through and troubleshooting |

Only `manifest`, `source/`, `components/` and `images/` go into the package.

## Installing

1. **Developer mode**, once: on the remote press Home three times, Up twice, then Right, Left, Right, Left, Right.
   Accept the agreement, choose a developer password, and let the TV restart.
2. **The password**, kept on this machine only. Either set it for one run:

   ```bash
   ROKU_DEV_PASSWORD='…' ./deploy.sh
   ```

   or put it in `roku-metrics-app/.roku_dev_password` (one line) and make it private. `deploy.sh` refuses a
   password file other users can read. Git ignores the file.

   ```bash
   chmod 600 roku-metrics-app/.roku_dev_password
   ```

3. **Install and launch:**

   ```bash
   ./roku-metrics-app/deploy.sh
   ```

   `--no-launch` installs without starting it. `ROKU_IP=… ./deploy.sh` targets another Roku for one run; change
   `roku_target.sh` to change the default.

`deploy.sh` zips the app into `ADAI_ROKU_STAGE_DIR` (default `/tmp/adai-roku-stage`), uploads it to the TV's
developer installer (`http://<roku>/plugin_install`, user `rokudev`, digest auth), and launches it over ECP
(`POST http://<roku>:8060/launch/dev`). The password goes to `curl` on standard input, never on its command line,
and is never printed. Exit codes: 0 installed, 1 the install failed (unreachable, wrong password, or an installer
error, which it prints), 2 a usage or setup error.

**If the launch is refused:** the install still counts. The TV's "Control by mobile apps" setting
(Settings > System > Advanced system settings) limits what ECP accepts; allow network access there, or open the
app from the Home screen, where a sideloaded app shows as "dev".

**One sideloaded app at a time.** A Roku holds a single developer app. Installing another one replaces this one.

## Debugging

The BrightScript console: `telnet 192.168.1.35 8085` while the app runs (compile errors and crashes show there).

## Tests

- `tests/scripts/roku_deploy_test.sh` (ctest `ScriptsTests_roku_deploy_test`): `deploy.sh` against a stub `curl`:
  what is packaged, the password handling, the installer's replies, the launch.
- `tests/scripts/test_roku_app_folder.py` (ctest `ScriptsTests_roku_app_folder`): the manifest, the image sizes,
  the components and the scripts they load, and that the password file and zips can't be committed.
- `tests/scripts/roku_test_server_test.sh` (ctest `ScriptsTests_roku_test_server_test`, skipped with no
  `metrics_api_server` built) and `tests/scripts/test_roku_walk.py` (ctest `ScriptsTests_roku_walk`): the walk-through
  tools.
- Off the TV (TD-609): `npm ci` in `tests/roku/` once, then ctest runs `RokuBrsTests_shared_fixtures` (`source/logic/`
  against the fixtures shared with the Tizen app), `RokuBrsTests_settings`, `RokuBrsTests_display`,
  `RokuBrsTests_polling`, `RokuBrsTests_poll_run` (TD-610's rules, the last with recorded server responses) and
  `RokuBrsTests_dashboard` (TD-611's cards, layout, focus and key map), `RokuBrsTests_picker` and
  `RokuBrsTests_settings_form` (TD-612's picker and Settings rules), `RokuBrsTests_chart_math` and
  `RokuBrsTests_gauge` (TD-613's chart and gauge geometry), `RokuBrsTests_sample_quality` (TD-614's card
  and pairs panel), `RokuBrsTests_awake` (the screensaver keep-awake),
  `RokuTests_bsc` (BrighterScript's compiler over the whole app) and `RokuTests_runner`. Without the packages they're
  skipped.
