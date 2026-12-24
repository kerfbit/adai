# Installing and checking the Roku dashboard

How to put `roku-metrics-app/` on a Roku TV, point it at a `metrics_api_server`, and check it on the TV (TD-615).
It is written from what was done on the owner's Roku TV (a 55R6A5R, Roku OS 16.0.4, at `192.168.1.35`).

**Checked on that TV (December 23, 2026).** Installing, launching and keeping the TV awake were done there, and the
walk-through below passed every step on it: every screen, both layouts, the picker, Settings, the chart in both modes,
the sample-quality views, a stopped server and an evicted session. Only `deploy.sh`'s failure messages haven't been
seen from a Roku: they are Roku's documented ones.

## What you need

- A Roku TV or Roku player on the same network as the machine with this repository.
- This machine: `bash`, `curl`, `zip` and `unzip` for installing. For the check, also `python3`, a built
  `metrics_api_server` (`cmake --build --preset=debug --target metrics_api_server`) and, for the expected card text,
  the pinned test packages (`npm ci` in `tests/roku/`).
- The TV's address. `roku_target.sh` holds it (`192.168.1.35`); `ROKU_IP=…` overrides it for one run.

## 1. Turn on developer mode (once)

On the Roku remote, press **Home** three times, **Up** twice, then **Right, Left, Right, Left, Right**. The
developer settings screen opens. Enable the installer, accept the agreement, choose a **developer password**, and
let the TV restart.

The password is only for installing. Keep it on this machine: set `ROKU_DEV_PASSWORD` for one run, or put it on one
line in `roku-metrics-app/.roku_dev_password` and run `chmod 600` on it. Git ignores the file, and `deploy.sh` refuses
the file if other users can read it.

## 2. Install and launch

```bash
./roku-metrics-app/deploy.sh
```

It packages `manifest`, `source/`, `components/` and `images/`, uploads them to the TV's developer installer, and
launches the app. A sideloaded app appears on the Home screen as **dev**, and a Roku holds only one: installing
another replaces it.

| What `deploy.sh` says | What to do |
|---|---|
| `Install Success.` then `Launched.` | Nothing: the app is on screen. |
| `Identical to previous version` | Nothing changed since the last install; it still launches. |
| `Couldn't reach the Roku's installer` | The TV is off, not in developer mode, or at another address (`ROKU_IP=…`). |
| `The Roku refused the developer password (HTTP 401)` | Wrong password; it's the one chosen in step 1. |
| `Install failed (HTTP …): …` | The installer's own message follows; a compile error shows on the console (below). |
| `Installed, but the Roku refused to launch it over ECP` | See "Control by mobile apps" below, or open **dev** from the Home screen. |

## 3. Point it at a server

With no session chosen, the app opens the session picker on the default server, `192.168.1.16:8081`. Press `*` for
Settings: **OK** on Server or Port opens the keyboard. Type the value, then save. Settings also has the poll
interval and the chart mode, and the app keeps all of them on the TV between runs.

The keys:

| Key | Does |
|---|---|
| Arrows | Move between cards |
| `*` | Settings |
| Play/Pause | Refresh now |
| Rewind | The session picker |
| Fast-forward | Switch the chart between epochs and samples |
| OK on Session Totals / Sample Quality | The picker / the lowest-scoring pairs |
| Back | Close what's open; on the dashboard, leave the app |

## 4. The TV stays on while the app is open

The app reports a key press to the TV every 30 seconds, so the screensaver never starts. On the owner's TV this also
stopped the TV's power-saving switch-off: it stayed on overnight with the app open. That is intended for a
dashboard. **Leave the app (Back, or Home) or switch the TV off yourself** when you're done.

## 5. Check it on the TV (the walk-through)

This is TD-615's check, which since TD-619 checks the screen itself. A throwaway `metrics_api_server` on this machine
holds test sessions: the same chatbot and LeJEPA data as the off-TV tests, a 300-sample session, one with numbers
past 2^31 (TD-616) and one for the last digit's rounding (TD-619). `ecp_walk.py` drives the TV through every view over
ECP. After each step it reads what the TV shows (ECP's read-only `query/sgnodes/all`) and compares it with what the
app's own logic works out off the TV. It asks you only what text can't show (whether something is clipped or drawn
properly), and at the two Settings steps, where you type. The report says how each step was checked.

```bash
roku-metrics-app/tools/test_server.sh start
```

It prints the address the TV can reach it at, for example `Server: 192.168.1.20  Port: 18081`. Then:

```bash
python3 roku-metrics-app/tools/ecp_walk.py --console
```

At the Settings step, set Server and Port to the printed address and save. The walk goes on through:
- a port that isn't a number, which Settings should refuse (TD-617);
- the picker;
- the chatbot layout, printing the text each card should show, worked out off the TV by the app's own logic, and
  checking every card against it;
- focus and refresh;
- Sample Quality and its pairs;
- the samples-mode chart on 300 samples (with `--console`, its redraw time comes from the TV's debug console);
- both LeJEPA layouts;
- large numbers, which should keep their decimals (TD-616);
- a number's last digit, which should be the stored value's (TD-619; for a few values the Tizen app shows one higher
  until TD-620);
- the server stopped and restarted (offline and recovery);
- a session the server drops (the picker should open);
- Back leaving the app.

`--list` shows the steps and `--only lejepa,offline` runs just those. With `--unattended` it asks nothing: the steps
checked on the screen still pass or fail, and the rest are recorded as not checked. With `--console` the report also
counts the OKs the TV passed on after closing a list. The report goes to `roku_walk_report.md`.
Rerun it after changing the app. Stop the test server afterwards:

```bash
roku-metrics-app/tools/test_server.sh stop
```

The walk never needs the developer password. The steps that stop the server run only against the local test
server, never against a real one.

## Troubleshooting

- **Control by mobile apps.** The TV's Settings > System > Advanced system settings > Control by mobile apps
  decides what ECP (port 8060) may do, under Network access. Its *Default* is limited: that accepts `deploy.sh`'s launch
  and the read-only queries but refuses key presses with HTTP 403. For the walk, set it to *Permissive* (seen on the
  owner's TV, December 23, 2026), and back afterwards if you like. A 403 while it is already Permissive means the app
  had left the screen, usually after a Back on the dashboard: the walk says so. Open the app again and rerun from that
  step with `--only`.
- **The app shows "Reconnecting" or "Offline".** The server isn't reachable from the TV. Check the address in
  Settings, that the server is running, and that this machine's firewall lets the TV reach the port (18081 for the
  test server, 8081 for the real one).
- **The picker opens by itself.** The session being watched is gone from the server (it ended and was dropped, or
  the server restarted without it). Pick another one.
- **The debug console.** `telnet 192.168.1.35 8085` while the app runs shows compile errors, crashes and the
  chart's `LossChart: redrew N nodes in M ms` lines. The TV allows one console client at a time, so don't open it
  while `ecp_walk.py --console` is reading it.
- **Uninstall.** Developer mode's installer page (`http://192.168.1.35/`, user `rokudev`, the developer password)
  has a Delete button. Installing another sideloaded app replaces this one.
