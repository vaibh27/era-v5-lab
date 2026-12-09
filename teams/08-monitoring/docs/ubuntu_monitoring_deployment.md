# Deploy the monitoring dashboard on an Ubuntu host

This runbook is for an agent deploying the Team 08 monitoring stack on `<host>` (Linux x86_64). It installs ClickHouse and Grafana in Docker, loads an example run, and exposes Grafana through an SSH tunnel. The repository contains many independent projects; this runbook deploys the monitoring stack, not training or all other projects.

## Before starting

- Obtain SSH access and a user with sudo access. Confirm the intended repository branch or commit and whether the dry run or another run should be loaded.
- Check `cat /etc/os-release`, `df -h`, and `free -h`. The kernel version alone does not identify the Ubuntu release. Ensure the host has adequate disk space for the actual metrics and backups.
- Inspect any existing Docker containers, ports, volumes, and deployment before making changes. Do not overwrite an existing deployment or load data under an existing run ID without checking with its owner.
- Clone the repository over HTTPS from `https://github.com/theschoolofai/era-v5-lab.git`. The host needs access to the repository. A clone does not include uncommitted files, ignored data, or existing database contents.
- This is a private initial setup: Grafana and the ClickHouse HTTP interface bind to server loopback. The ClickHouse default user has no password in this example; host users and containers on the Compose network must therefore be trusted. Do not expose these services publicly. For wider access, configure authenticated, least-privilege ClickHouse users and a secured HTTPS endpoint.

## 1. Install prerequisites and obtain the code

Follow [Docker's Ubuntu installation instructions](https://docs.docker.com/engine/install/ubuntu/) for the detected release, including the Docker Compose plugin. Install `git`, `python3`, and `openssl` using the host's package manager if missing. Verify:

```bash
sudo docker run --rm hello-world
sudo docker compose version
python3 --version
```

Clone or update an appropriate checkout without overwriting local work:

```bash
git clone https://github.com/theschoolofai/era-v5-lab.git ~/era-v5-lab
cd ~/era-v5-lab
git checkout <branch-or-commit>
git rev-parse HEAD
```

Replace the placeholder with the agreed branch or commit. If the checkout already exists, inspect its status first. Ensure `teams/05-architecture/results/dryrun2-1234/metrics.jsonl` exists if using the example below; otherwise obtain the chosen run's data separately.

## 2. Configure the services

Create a deployment directory outside the checkout. Only create the password file if this is a new installation; changing it later does not automatically reset a persisted Grafana admin password.

```bash
mkdir -p ~/era-monitoring/provisioning/datasources
cd ~/era-monitoring
umask 077
printf 'GRAFANA_ADMIN_PASSWORD=%s\n' "$(openssl rand -hex 24)" > .env
```

Keep `.env` private and do not commit or print its contents into agent logs. Create `~/era-monitoring/compose.yaml`:

```yaml
services:
  clickhouse:
    image: clickhouse/clickhouse-server:24.8-alpine
    restart: unless-stopped
    environment:
      CLICKHOUSE_DB: default
      CLICKHOUSE_DEFAULT_ACCESS_MANAGEMENT: "1"
    ports:
      - "127.0.0.1:8123:8123"
    volumes:
      - clickhouse_data:/var/lib/clickhouse
    ulimits:
      nofile:
        soft: 262144
        hard: 262144

  grafana:
    image: grafana/grafana:13.3.1
    restart: unless-stopped
    depends_on:
      - clickhouse
    environment:
      GF_INSTALL_PLUGINS: grafana-clickhouse-datasource
      GF_SECURITY_ADMIN_USER: admin
      GF_SECURITY_ADMIN_PASSWORD: ${GRAFANA_ADMIN_PASSWORD}
      GF_AUTH_ANONYMOUS_ENABLED: "false"
    ports:
      - "127.0.0.1:3000:3000"
    volumes:
      - grafana_data:/var/lib/grafana
      - ./provisioning/datasources:/etc/grafana/provisioning/datasources:ro

volumes:
  clickhouse_data:
  grafana_data:
```

ClickHouse 24.8 matches the repository instructions; Grafana 13.3.1 is the version recorded for the dashboard design preview. The plugin is downloaded at startup, so the server needs access to Grafana's plugin distribution. For a reproducible long-lived deployment, validate and pin a plugin version too.

Create `~/era-monitoring/provisioning/datasources/clickhouse.yaml`:

```yaml
apiVersion: 1
datasources:
  - name: ClickHouse
    uid: era-v5-clickhouse
    type: grafana-clickhouse-datasource
    isDefault: true
    jsonData:
      host: clickhouse
      port: 9000
      protocol: native
      username: default
      defaultDatabase: default
```

The hostname `clickhouse` resolves on the Compose network. Start and inspect the services:

```bash
cd ~/era-monitoring
sudo docker compose up -d
sudo docker compose ps
sudo docker compose logs --tail=50
```

Wait until ClickHouse is ready. If Grafana starts before it, retry the datasource test after ClickHouse is ready. Check plugin installation in Grafana logs if the datasource type is unavailable.

## 3. Initialize and load metrics

From the repository root, create the schema and rollups before ingesting data:

```bash
cd ~/era-v5-lab
sudo docker compose -f ~/era-monitoring/compose.yaml exec -T clickhouse \
  clickhouse-client --multiquery < teams/08-monitoring/clickhouse/schema_v1.sql
sudo docker compose -f ~/era-monitoring/compose.yaml exec -T clickhouse \
  clickhouse-client --multiquery < teams/08-monitoring/clickhouse/rollups_v1.sql
```

For an initial dry-run demonstration, after confirming that this run ID is not already in use:

```bash
python3 -I teams/08-monitoring/clickhouse/load_jsonl.py \
  --run-id dryrun2-1234 \
  teams/05-architecture/results/dryrun2-1234/metrics.jsonl

sudo docker compose -f ~/era-monitoring/compose.yaml exec -T clickhouse \
  clickhouse-client --query \
  "SELECT run_id, count() FROM default.metrics_raw GROUP BY run_id"
```

The loader uses `http://127.0.0.1:8123` by default and replaces existing rows for the loaded run ID. For a growing metrics file, use the documented `watch_jsonl.py` workflow instead, with one watcher per file and a supervisor if continuous ingestion is required. The watcher must have access to the actual file; copying a snapshot does not create a live feed. See [ClickHouse README](../clickhouse/README.md) for supported inputs, event loaders, and watcher semantics.

## 4. Connect and import dashboards

On the user's computer, create an SSH tunnel and keep it open:

```bash
ssh -L 3000:127.0.0.1:3000 <user>@<host>
```

Open `http://localhost:3000`, sign in as `admin` with the password in the server's private `~/era-monitoring/.env` file, and change or securely store it. Convey credentials through an approved secure channel, not chat or logs.

1. In Grafana, open **Connections → Data sources → ClickHouse**, then **Save & test**.
2. Open **Dashboards → New → Import** and upload `teams/08-monitoring/grafana/private_v1.json` from the checkout available to the browser.
3. Select the ClickHouse datasource if prompted and choose `dryrun2-1234` in the run selector.
4. Verify that the run has plotted values and the Grafana datasource health check succeeds. Some panels remain empty until their specific metrics, events, or evaluation data are loaded.

See [Grafana README](../grafana/README.md) for the public and data-run dashboards and their data requirements. The public dashboard's saved run default must be updated when appropriate.

## 5. Operations and handoff

```bash
cd ~/era-monitoring
sudo docker compose ps
sudo docker compose logs --tail=100
sudo docker compose restart
```

The named Docker volumes persist database and Grafana state across container recreation. Arrange and test backups of both volumes and the private configuration, including `.env`. Do not run `docker compose down -v` unless deletion of the stored data is intended. Confirm the services recover after a restart and that the data remains present.

Report the deployed commit, image versions, service status, datasource test, loaded run and row count, dashboard URL and any missing inputs. Do not include secrets. The SSH tunnel provides private access only. A public deployment requires separate decisions on authentication, HTTPS, restricted database access, continuous ingestion, and approved public content. The repository's [public-page README](../public-page/README.md) describes its separate exporter-based page.

## 6. Deploy the custom public training page

This is a separate HTML page, not the Grafana public dashboard. Its exporter reads ClickHouse and writes `data.json` and `status.json`; the page and both files must be served from the same origin. Complete sections 1 to 3 and load the intended run first. Confirm the public run ID, label, hostname, approved wording and hosting arrangements before exposing it. The project notes that multi-rank logging, and run-to-dataset mapping remain open decisions for public release.

### Create a read-only ClickHouse account

Generate a random password using a secure secret store and create the `public_page` user and grants using the exact SQL in [public-page README](../public-page/README.md#clickhouse-access). Run these statements as an authorized ClickHouse administrator. Do not put the password in the repository, shell history, chat, command arguments or logs. Keep ClickHouse port 8123 private. If the account already exists, verify its grants and coordinate credential changes instead of recreating it.

Store the user and password in a mode-600 environment file readable only by the account running the exporter. Use values in systemd `EnvironmentFile` format; a randomly generated hexadecimal password avoids quoting issues. For example, the file should contain `PUBLIC_CH_USER=public_page` and `PUBLIC_CH_PASSWORD=<secret>`. The default endpoint is `http://127.0.0.1:8123/`.

### Prepare and test the exporter

Create a new empty serving directory owned by the exporter account and copy the committed page and fonts into it:

```bash
mkdir -p ~/era-monitoring/public-site
cp ~/era-v5-lab/teams/08-monitoring/public-page/site/index.html ~/era-monitoring/public-site/index.html
cp -R ~/era-v5-lab/teams/08-monitoring/public-page/site/fonts ~/era-monitoring/public-site/fonts
```

For a fresh deployment verify the directory is empty before copying; do not publish leftover preview data. Load the credentials into the exporter's environment using the host's secure secret mechanism. Then generate a snapshot with the agreed run ID and public label:

```bash
cd ~/era-v5-lab/teams/08-monitoring/public-page
python3 exporter.py --run '<run-id>' --label '<public run label>' \
  --out "$HOME/era-monitoring/public-site/data.json" --once
```

Check that `data.json` and `status.json` exist, correspond to the selected run, and contain only approved public content. Do not use `--sample-preview` or `--rehearsal-composition` for deployment. The composition table stays empty until a reliable run-to-dataset mapping exists.

After the one-time export succeeds, configure a dedicated systemd service to run the same command with `--every 10` instead of `--once`. Use an absolute path for the Python script and output file, a dedicated unprivileged service account, a protected `EnvironmentFile`, and `Restart=on-failure`. Grant that account write access only where needed. Enable and start the service, check its logs without exposing credentials, and confirm `status.json` advances over multiple cycles. The exporter keeps the last good files if a cycle fails, so inspect both service logs and page freshness.

### Serve and verify

For an initial private check, serve the directory on loopback:

```bash
cd ~/era-monitoring/public-site
python3 -m http.server 8080 --bind 127.0.0.1
```

From the user's computer, forward it with `ssh -L 8080:127.0.0.1:8080 <user>@<host>`, then open `http://localhost:8080/`. This temporary server is for checking, not the long-running public server.

For public hosting, configure the agreed web server and HTTPS hostname to serve only the prepared directory. Make `data.json` and `status.json` revalidate rather than serve stale cached copies. Keep Grafana, ClickHouse, the credentials file and repository outside the publicly served directory. Confirm the hostname, TLS, firewall, public wording and exposure are approved before enabling access. Verify the page in a browser, both JSON requests, fresh status over successive cycles, and recovery after restarting the exporter and web server. A static upload by itself does not keep the dashboard current.
