# Custom public training page trial

**Team:** 08 Monitoring

**Date:** 5 December 2026

This local page uses the Step 2 option F theme and reads the dry run 2 records through a read-only exporter. The Team 11 chart descriptions are read at export time. Header, tile and notice wording are proposals for review.

**Labels:** Observed means checked in this local trial. Limitation means the result is incomplete or needs a decision. Not tested means evidence is not available.

| Spec item | Custom page | Grafana trial |
|---|---|---|
| Light and dark theme, header and type | Observed: option F colours, header band, Inter and Source Serif 4, with device theme. | Limitation: the custom treatment did not appear in the shared view. |
| Header and run strip | Observed: school name, title, intro, run label and step. Status and time fields are omitted. | Limitation: the fixed-run view needs a separately generated dashboard. |
| Four tiles | Observed: 2.056 held-out bits per byte, change -0.037, 8.37 M scored tokens, 1,221 steps and 2,644 scored tokens per second. | Observed: the trial uses numeric counts. Limitation: compact M and B formatting is not verified. |
| Hero chart and notices | Observed: real evaluation points, horizontal grid, endpoint, tooltip and event feed. | Observed: real data loads. Limitation: some notice text clips. |
| Other charts and detail sections | Observed: training loss, held-out loss, throughput, learning rate, step-bucket loss, tokens per byte, expert balance and step time. | Observed: the same public chart sources load in the fixed-run view. |
| Dataset composition | Limitation: the source table is keyed by dataset version and has no verified link to the run. The local preview can explicitly display Team 01 rehearsal data, labelled as a different dataset; the run-specific view remains empty until that mapping is established. | Limitation: the local version selector has no confirmed value for this run. |
| Updates and failure | Observed: a scratch checkpoint appeared in the open page in 7.06 seconds. The scratch row was removed. During a database interruption the page showed a delayed message; the exporter logged retained snapshots and resumed after restart. | Not tested in this comparison. |
| Phone | Observed: two tile columns and single chart column at a 390 px emulated width. | Observed: tiles stack in one column. |
| First load | Observed: 2.02 seconds to load event and 2.25 seconds to first chart in one simulated mobile load. | Observed: 10.44 seconds to load event in the earlier fixed-run test. |
| Public rules | Observed: generated content is checked for the existing hardware and cost pattern, handles and em or en dashes before an atomic write. | Observed: the trial tests apply the public checks. |

## Measurements

One cold local mobile run used 150 ms simulated latency, 1.6 Mbit/s and 4x CPU slowdown. Chrome observed 340,453 transferred bytes during a 25 second window, including repeat JSON refreshes. Cross-origin font transfer accounting may be incomplete. This is not a Lighthouse result. At that earlier measurement the JSON snapshot was 105,427 bytes. Eight recent exporter cycles averaged 0.738 seconds, with a worst observed cycle of 1.328 seconds. A later export with parallel arrays and rounded chart values is 31,551 bytes. In a three-minute open-page test, 17 refresh requests transferred 541,527 bytes after the initial request; 573,390 bytes includes the initial request. All requests returned 200 because the export timestamp changes each cycle. An unchanged snapshot returned 304 when tested separately. The exporter was restarted during the measurement, changing the snapshot from 31,563 to 31,551 bytes. After the status file change, `data.json` is 31,492 bytes and the status file is 124 bytes. Over three minutes, Chrome observed one data request of 31,792 transferred bytes and 18 status requests totalling 7,632 bytes, including the initial status request. The 17 subsequent refreshes accounted for 7,208 bytes. No further data download was needed because the content hash stayed the same. Transfer counts use Chrome resource timing and include its transfer-size accounting. These are local trial measurements and are not a production capacity estimate.

## Step zero in the training records

The trainer writes an initial held-out evaluation at step 0 before training. Its logging helper fills missing training fields with placeholders: for example, `loss_ntp` and `tokens_per_second` are zero, and `lr` is the configured peak of 0.001 rather than the first training step value of about 0.0000164. The original record has no `perf/step_ms`. The exporter identifies the evaluation record using step 0 and the presence of `val/` fields, then excludes its training fields before calculating charts and smoothed lines. Held-out evaluation values are retained. ClickHouse stores fields separately, so the local filter associates fields by run, rank and recorded time; this association needs confirmation for future data. The existing Grafana public panels use the same stored training placeholders and can show the same false initial values.

## Problems and open points

- Team 05 must confirm how scored tokens and step times are logged across ranks. Repeated records for a rank and step are deduplicated by latest recorded time. The token and throughput tiles are withheld if more than one rank is present; their multi-rank meaning is not established.
- The scored token throughput tile and the existing throughput chart have different inputs. The tile excludes padding, while the existing chart uses the logged throughput series. The team and Team 11 should decide how to describe or align them.
- Metric timestamps in this dry run are synthetic. Notices use their event timestamp when present and leave it blank otherwise. A trustworthy metric time fallback has not been established.
- The dataset composition table needs a verified run to dataset version mapping before rows can be displayed.
- CSS and chart layout are close to the preview, but the SVG rendering is a local implementation. The run strip intentionally omits unverified status and times. Direct labels use a reserved area when there is room; otherwise the legend is used. Touch interaction needs further usability review.
- Google Fonts are still loaded remotely. Self-hosting requires a hosting decision.

## Deployment and approval

TSAI would host the static page and data file and run the exporter on a 10 second schedule with a read-only ClickHouse account, alongside the approved Team 11 text file. The next run needs a new `--run` value and an appropriate label. The run to dataset mapping, multi-rank semantics and approved public text must be resolved before publishing.

Needs approval:

- Team 11: header, intro, tile and notice text.
- Team 05: stop writing training fields in the initial evaluation record, confirm the record association, and confirm whether scored tokens and step times are logged per rank.
- The team and Team 11: approve the padding-related mismatch between the scored token throughput tile and the all-token throughput chart, including its explanatory note.
- TSAI: hosting and font delivery.

## Checks

The full Team 08 test command has 11 pre-existing collection errors in other Team 08 modules, unrelated to this work. These include missing PyTorch and existing import or access setup. The focused command passes: `uv run --no-project --with pytest --with numpy pytest teams/08-monitoring/public-page teams/08-monitoring/grafana -q`. The interruption test's initial file comparison included an export that completed while shutdown was beginning, so it is not used as evidence of byte identity; the later retained-snapshot logs and delayed page were observed. Screenshots and measurement files are under `out/screenshots/custom_page/`.

## Local composition preview

The optional composition preview displays 38 packs from Team 01's `rehearsal-p1536` rehearsal. Its rows were adapted from the reconciled ledger, shard summary and pack table in `teams/01-data-a/jobs/logs/2026-11-19-first-training-rehearsal-38packs/`. This is not dry run 2's composition. The status, elapsed time and start time shown by the example run header are illustrative. Both previews require explicit exporter flags.
