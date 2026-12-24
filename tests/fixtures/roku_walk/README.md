# Roku walk fixtures (TD-619)

Screen dumps from the owner's Roku (55R6A5R, Roku OS 16.0.4), for `tests/scripts/test_roku_walk.py`. They test how
`roku-metrics-app/tools/ecp_walk.py` reads the TV's screen.

- `sgnodes_lejepa_dashboard.xml`: ECP's `GET /query/sgnodes/all`, recorded on December 23, 2026, with the app showing a
  LeJEPA session's dashboard. The picker, Settings and the pairs panel are hidden, and the focus is on Epoch Progress.
  The server's address was changed to `192.0.2.16`, a documentation address; nothing else was changed.

The tests change attributes of a copy (a value, an overlay's `visible`) for the cases the recording doesn't show.
Record a dump with:

```bash
curl -s http://<tv>:8060/query/sgnodes/all > dump.xml
```

It's a read-only query. Remove the server's address and anything else private before adding a dump here.
