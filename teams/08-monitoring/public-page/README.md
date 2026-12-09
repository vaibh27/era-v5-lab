# Public training page

The page reads a data snapshot and a small status file. The exporter refreshes status on every successful cycle and replaces data only when its content changes. The exporter reads ClickHouse over HTTP using a user restricted to SELECT queries. It does not need write access. The composition table cannot yet be associated reliably with a run, so it remains empty until a run to dataset version source is available.

## ClickHouse access

Create a dedicated user with a securely generated secret supplied outside the repository. Run the following statements using an authorised ClickHouse administrator.

```sql
CREATE USER public_page IDENTIFIED WITH sha256_password BY '<secret>' SETTINGS readonly = 1;
GRANT SELECT ON default.metrics_raw TO public_page;
GRANT SELECT ON default.run_events TO public_page;
GRANT SELECT ON default.shard_composition TO public_page;
```

## Run locally

The committed `site/index.html` contains the page. Its Latin-subset Inter and Source Serif 4 fonts are self-hosted in `site/fonts/`; their OFL notices are in `site/fonts/OFL.txt`. Inter is a variable font covering weights 400, 500 and 600. The exporter creates `site/data.json` and `site/status.json`; these generated files do not need to be committed. Start ClickHouse and load the run's data first. From the repository root in PowerShell:

```powershell
cd teams/08-monitoring/public-page
$env:PUBLIC_CH_USER = 'public_page'
```

Set `PUBLIC_CH_PASSWORD` in the environment using your local secret management method. Do not put credentials in a committed file or expose the ClickHouse HTTP port publicly. The exporter connects to `http://127.0.0.1:8123/` by default. If needed, set `PUBLIC_CH_URL` to another HTTP(S) endpoint without credentials in the URL; use HTTPS for a remote endpoint.

Generate an initial snapshot:

```powershell
python exporter.py --run dryrun2-1234 --label "Dry run 2" --out site/data.json --once
```

After it succeeds, start the exporter to refresh the files every 10 seconds:

```powershell
python exporter.py --run dryrun2-1234 --label "Dry run 2" --out site/data.json --every 10
```

In another PowerShell window, from the repository root, start a local web server:

```powershell
cd teams/08-monitoring/public-page/site
python -m http.server 8080 --bind 127.0.0.1
```

Open `http://127.0.0.1:8080/`. Each export cycle prints its duration and data file size. On an error, the last good data and status files are kept, so the page reports a delayed update. Change the run and label for another run.

For the local design preview, add `--sample-preview --rehearsal-composition` to the exporter command. The first flag shows clearly marked example run details. The second displays Team 01's `rehearsal-p1536` composition after it has been loaded into ClickHouse. This rehearsal is a different dataset from dry run 2 and must not be presented as that run's composition.

## Prepare for deployment

TSAI should start with a new, empty serving directory, copy `index.html` and the `fonts/` directory into it, and generate fresh data without the preview flags. For example, from `teams/08-monitoring/public-page` in PowerShell, after setting the ClickHouse environment variables:

```powershell
New-Item -ItemType Directory -Path ../../../out/public-dashboard-serving -ErrorAction Stop
Copy-Item site/index.html ../../../out/public-dashboard-serving/index.html
Copy-Item -Recurse site/fonts ../../../out/public-dashboard-serving/fonts
python exporter.py --run "<run-id>" --label "<public run label>" --out ../../../out/public-dashboard-serving/data.json --once
```

Replace `<run-id>` and `<public run label>` with the actual values. After the initial export succeeds, run the same command with `--every 10` in place of `--once` as a background service, and serve the directory with a web server. The exporter creates both JSON files there. This avoids publishing illustrative run details or rehearsal composition as live data.

Serve the page and JSON files from the same origin, and configure the server to revalidate `status.json` and `data.json`. The exporter must run continuously where it can reach ClickHouse; a static hosting deploy alone does not update the files. A multi-rank logging contract, run to dataset mapping, public wording and hosting remain open decisions before public release.

## Run header and job events

The exporter reads Team 07 `v5-event/1` job events from `run_events`. It shows the first valid start time in IST, a held or requeued status, and a finished status and wall-clock elapsed time when the latest job end has cause `done`. Elapsed includes pauses and restarts. Missing, ambiguous, invalid or future timestamps suppress fields. A start alone does not prove a run is active: running status and live elapsed remain hidden until a reliable liveness contract is available. Preview values remain explicitly labelled and are not production data.

Event files must reach the ClickHouse host. Load them with `clickhouse/load_run_events.py --events <file-or-directory>` as described in the [ClickHouse README](../clickhouse/README.md#9-open-infrastructure-health-events-load_run_eventspy). For continuous updates, arrange a supervised periodic ingestion process with a reliable file transfer or shared storage, using the correct run IDs. Validate its permissions, repeated ingestion and failure monitoring for the actual source before enabling it. Do not combine `--events` and `--commits` for the same run. The public reader's existing `run_events` grant covers the header query. Dry run 2 has no known job events, so those fields remain hidden.
