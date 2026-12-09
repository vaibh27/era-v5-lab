# Public Dashboard: Step 4 Recommendation

**Owner:** Team 08 (Monitoring & Records)

**Date:** 5 December 2026

**Recommendation:** build the public page as a small custom web page that reads the same ClickHouse data as Grafana. Keep the private dashboard in Grafana, unchanged.

## 1. Why not Grafana for the public page

We tried Grafana first with the Step 2 theme (Grafana 13.3.1, dry run 2 data). Details: `dashboard_theme_grafana_trial.md`.

| Need | Grafana public link | Custom page |
|---|---|---|
| Step 2 look: header band, serif title, cards, option F colours | Not possible. Theme CSS in a text panel is ignored on the public link. | Matches the preview. |
| Run selection | Public links do not fill in `$run` or other variables. Each run needs a separately generated, pinned dashboard. | One flag: `--run <run id>`. |
| Phone | Stat panels stack one per row and take most of the screen. | Tiles two by two, charts in one column. |
| First load (simulated mobile, 390 px) | About 2.97 MB, 10.4 s to load event. | About 60 KB of page and data, 2.0 s to load event. |
| Safety | Theme CSS needs HTML sanitising turned off for the whole instance, which lets any editor's text panel run scripts for every viewer. | Static files only. No editor, no scripts from data. |
| Database load | Every open browser runs its own queries. | One exporter runs the queries every 10 s, whatever the audience size. |

## 2. How the custom page works

```
Training run -> loader -> ClickHouse            (unchanged)
                             |
                             v  every 10 s, read-only user, fixed queries
                         exporter.py
                             |  checks the public rules, writes atomically
                             v
               status.json  (every cycle, about 120 bytes: time and data hash)
               data.json    (only when the data changes, about 32 KB)
                             |
                             v  any static web server
                         visitor's browser
                             loads index.html once (about 25 KB)
                             every 10 s: fetches status.json
                             hash changed: fetches data.json and redraws
                             status older than 60 s: shows "Data delayed"
```

- **Same data, same panels:** the exporter's queries follow the existing public Grafana panels, with the Team 11 chart descriptions read at export time.
- **Freshness:** a new metric reaches the page within about 20 s of reaching ClickHouse. A new checkpoint notice appeared in 7 s in the local test.
- **Traffic:** an open page with no new data uses about 7 KB every 3 minutes.
- **Failures:** if ClickHouse or the exporter stops, the page keeps the last good data, shows "Data delayed since HH:MM IST" and recovers by itself. Tested by stopping ClickHouse for 90 s.
- **Public rules:** before each write the exporter rejects hardware and machine names, cost terms, personal handles and em or en dashes. Visitors never reach ClickHouse.

Code: `teams/08-monitoring/public-page/` (`queries.py`, `exporter.py`, `site/index.html`, tests). Local trial results: `dashboard_custom_page_trial.md`.

## 3. Private dashboard

Stays in Grafana. The lab team needs its run and bucket pickers, zoom, time ranges, the hardware, cost and system panels, and quick edits during a run. Both dashboards read the same tables, so the numbers agree. Giving the private dashboard the same series colours is optional and can come later.

## 4. What TSAI runs

1. A read-only ClickHouse user limited to the tables the exporter's queries read.
2. The exporter as a background service:
   `PUBLIC_CH_USER=... PUBLIC_CH_PASSWORD=... python exporter.py --run <main run id>`
3. Any web server serving the `site/` folder, at the address TSAI chooses. Short cache time on `status.json` and `data.json`.
4. For a new run: restart the exporter with the new `--run` value and run label.

No Grafana change is needed for the public page. The current public Grafana link can stay up until the new page is live.

## 5. Before going public

| Item | Owner |
|---|---|
| Header, intro, tile and notice wording | Team 11 |
| Stop writing training fields in the step 0 evaluation record (it logs placeholder loss 0, tokens per second 0 and learning rate 0.001). The page filters them for now; the current Grafana panels show them. | Team 05 |
| Confirm how scored tokens and step times are logged across ranks. The token and throughput tiles are withheld if more than one rank appears. | Team 05 |
| The tokens per second tile counts scored tokens only (2,644 on dry run 2); the existing chart includes padding (about 5,160). Align them or explain the difference on the page. | Team 08 with Team 11 |
| Link from run to dataset version, so the dataset composition table can show rows. | Team 08 with Team 01 |
| Check dry run 2 held-out numbers before they go public (bits per byte barely falls; held-out loss 9.8 against training loss 5.5). | Team 08 with Team 05 and Team 09 |
| Hosting address, and whether to self-host the two font files. | TSAI |

## 6. Timeline

| When (IST) | What |
|---|---|
| Sat 5 Dec | Step 3 mock-ups posted in the channel. |
| Sun 6 to Mon 7 Dec | Fold in channel feedback and approved wording; package for TSAI. |
| Tue 8 Dec, 6 PM | Final: page, exporter, tests and deployment notes handed to TSAI. |
