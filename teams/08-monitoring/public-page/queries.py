"""Read-only queries for the public training page."""

TILE_BPB = ('SELECT if(count() > 0, argMax(y, x), NULL) AS `Latest BPB`, if(count() > 1, argMax(y, x) - '
 'argMin(y, x), NULL) AS `Change vs previous eval` FROM (SELECT x, y FROM (SELECT step AS x, '
 "concat(run_id, ' validation_bpb') AS series, multiIf(countIf(name = 'validation_bpb') > 0, "
 "anyIf(value, name = 'validation_bpb'), countIf(name = 'val/bpb') > 0, anyIf(value, name = "
 "'val/bpb'), countIf(name = 'val/nll_nats') = 1 AND countIf(name = 'val/utf8_bytes') = 1 AND "
 "sumIf(value, name = 'val/utf8_bytes') > 0, sumIf(value, name = 'val/nll_nats') / (log(2) * "
 "sumIf(value, name = 'val/utf8_bytes')), NULL) AS y FROM metrics_raw WHERE name IN "
 "('validation_bpb', 'val/bpb', 'val/nll_nats', 'val/utf8_bytes') AND run_id = {run:String} AND "
 'value IS NOT NULL GROUP BY run_id, step) WHERE y IS NOT NULL ORDER BY x DESC LIMIT 2)')

TILE_TOKENS = ('SELECT if(uniqExact(rank) = 1, sum(v), NULL) AS tokens_trained FROM (SELECT rank, step, '
 'argMax(value, time) AS v FROM metrics_raw WHERE run_id = {run:String} AND name = '
 "'train/scored_tokens' AND value IS NOT NULL GROUP BY rank, step)")

TILE_STEP = 'SELECT maxOrNull(step) AS value FROM metrics_raw WHERE run_id = {run:String}'

TILE_THROUGHPUT = ('SELECT if((SELECT uniqExact(rank) FROM metrics_raw WHERE run_id = {run:String} AND name IN '
 "('train/scored_tokens', 'perf/step_ms') AND value IS NOT NULL) = 1, 1000 * sum(tokens) / "
 'nullIf(sum(ms), 0), NULL) AS throughput FROM (SELECT rank, step, argMaxIf(value, time, name = '
 "'train/scored_tokens') AS tokens, argMaxIf(value, time, name = 'perf/step_ms') AS ms FROM "
 "metrics_raw WHERE run_id = {run:String} AND name IN ('train/scored_tokens','perf/step_ms') AND "
 'value IS NOT NULL AND step IN (SELECT DISTINCT step FROM metrics_raw WHERE run_id = {run:String} '
 "AND name = 'perf/step_ms' AND value IS NOT NULL ORDER BY step DESC LIMIT 10) GROUP BY rank, step "
 "HAVING countIf(name = 'train/scored_tokens') > 0 AND countIf(name = 'perf/step_ms') > 0 AND ms > "
 '0)')

HELDOUT_BPB = ("SELECT x AS step, series, y AS value FROM (SELECT step AS x, concat(run_id, ' validation_bpb') "
 "AS series, multiIf(countIf(name = 'validation_bpb') > 0, anyIf(value, name = 'validation_bpb'), "
 "countIf(name = 'val/bpb') > 0, anyIf(value, name = 'val/bpb'), countIf(name = 'val/nll_nats') = "
 "1 AND countIf(name = 'val/utf8_bytes') = 1 AND sumIf(value, name = 'val/utf8_bytes') > 0, "
 "sumIf(value, name = 'val/nll_nats') / (log(2) * sumIf(value, name = 'val/utf8_bytes')), NULL) AS "
 "y FROM metrics_raw WHERE name IN ('validation_bpb', 'val/bpb', 'val/nll_nats', 'val/utf8_bytes') "
 'AND run_id = {run:String} AND value IS NOT NULL GROUP BY run_id, step) WHERE y IS NOT NULL ORDER '
 'BY step, series')

TRAINING_LOSS = ("SELECT step, run_id, value FROM metrics_raw WHERE name = 'loss_ntp' AND run_id = {run:String} "
 'AND value IS NOT NULL ORDER BY step')

TRAINING_LOSS_SMOOTH = ('SELECT step, run_id, avg(value) OVER (PARTITION BY run_id ORDER BY step ROWS BETWEEN 9 PRECEDING '
 "AND CURRENT ROW) AS smooth_value FROM metrics_raw WHERE name = 'loss_ntp' AND run_id = "
 '{run:String} AND value IS NOT NULL ORDER BY step')

HELDOUT_LOSS = ("SELECT x AS step, series, y AS value FROM (SELECT step AS x, concat(run_id, ' ', name) AS "
 "series, value AS y FROM metrics_raw WHERE name IN ('validation_loss', 'loss_ntp') AND run_id = "
 "{run:String} AND value IS NOT NULL UNION ALL SELECT step AS x, concat(run_id, ' "
 "validation_loss') AS series, sumIf(value, name = 'val/nll_nats') / sumIf(value, name = "
 "'val/scored_tokens') AS y FROM metrics_raw WHERE name IN ('val/nll_nats', 'val/scored_tokens') "
 'AND run_id = {run:String} AND value IS NOT NULL GROUP BY run_id, step HAVING countIf(name = '
 "'val/nll_nats') = 1 AND countIf(name = 'val/scored_tokens') = 1 AND sumIf(value, name = "
 "'val/scored_tokens') > 0) ORDER BY step, series")

TOKENS_PER_SECOND = ('SELECT step, run_id, pace_value AS value FROM (SELECT step, run_id, coalesce(anyIf(value, name = '
 "'tokens_per_second'), anyIf(value, name = 'tokens_per_s')) AS pace_value FROM metrics_raw WHERE "
 "name IN ('tokens_per_second', 'tokens_per_s') AND run_id = {run:String} AND value IS NOT NULL "
 'GROUP BY run_id, step, rank) ORDER BY step')

TOKENS_PER_SECOND_SMOOTH = ('SELECT step, run_id, avg(value) OVER (PARTITION BY run_id ORDER BY step ROWS BETWEEN 9 PRECEDING '
 "AND CURRENT ROW) AS smooth_value FROM metrics_raw WHERE name = 'tokens_per_second' AND run_id = "
 '{run:String} AND value IS NOT NULL ORDER BY step')

LEARNING_RATE = ("SELECT step, run_id, value FROM metrics_raw WHERE name = 'lr' AND run_id = {run:String} AND "
 'value IS NOT NULL ORDER BY step')

NOTICES = ("SELECT if(event_time IS NULL, '', formatDateTime(event_time, '%Y-%m-%d %H:%i', 'Asia/Kolkata')) "
 "AS `Time IST`, step AS Step, kind, multiIf(kind = 'restart', concat('Restart at step ', "
 "toString(step), ': ', multiIf(JSONExtractString(detail, 'cause') = 'done', 'finished', "
 "JSONExtractString(detail, 'cause') = 'saved_and_stopped', 'saved and stopped', "
 "JSONExtractString(detail, 'cause') = 'hang_watchdog', 'hang: watchdog restart', "
 "JSONExtractString(detail, 'cause') = 'heartbeat_stale', 'hang: heartbeat kill', "
 "JSONExtractString(detail, 'cause') = 'crash', 'crash: automatic retry', "
 "JSONExtractString(detail, 'cause') = 'crash_loop', 'crash loop: held', JSONExtractString(detail, "
 "'cause') = 'unknown_fatal', 'stopped as fatal, no reason given', JSONExtractString(detail, "
 "'cause') = 'nonfinite', 'NaN: held', JSONExtractString(detail, 'cause') = 'loss_spike', 'loss "
 "spike: held', JSONExtractString(detail, 'cause') = 'StrictLoadError', 'model keys differ: held', "
 "JSONExtractString(detail, 'cause') = 'FrozenChangedError', 'frozen tensor changed: held', "
 "JSONExtractString(detail, 'cause') = 'DataManifestError', 'other data: held', "
 "JSONExtractString(detail, 'cause') = 'EnvMismatchError', 'environment changed: held', "
 "JSONExtractString(detail, 'cause') = 'CheckpointError', 'no usable checkpoint: held', "
 "JSONExtractString(detail, 'cause') = 'nvme_full', 'save skipped: disk full', "
 "JSONExtractString(detail, 'cause') = 'IntegrityError', 'checksum mismatch', "
 "JSONExtractString(detail, 'cause') = 'RestoreCheckError', 'restore check failed', "
 "JSONExtractString(detail, 'cause') = 'UploadTimeout', 'upload timeout', "
 "JSONExtractString(detail, 'cause') = 'FencedError', 'another attempt owns the run: stopped', "
 "JSONExtractString(detail, 'cause') = 'ReshardError', 'cannot resume at this size: held', "
 "JSONExtractString(detail, 'cause') = 'startup_check_failed', 'startup check failed', "
 "JSONExtractString(detail, 'cause') = 'crash_ledger_unavailable', 'crash count not stored', "
 "'cause not published'), '.'), kind = 'checkpoint', concat('Checkpoint saved at step ', "
 "toString(step), '.'), event = 'alarm.throughput_drop', concat('Throughput fell below its "
 "baseline at step ', toString(step), '.'), event = 'alarm.spike_score' AND "
 "JSONExtractString(detail, 'metric') = 'gradient_norm', concat('Gradient spike alarm at step ', "
 "toString(step), '.'), event = 'alarm.spike_score' AND JSONExtractString(detail, 'metric') IN "
 "('loss_ntp', 'loss_mtp', 'loss'), concat('Loss spike alarm at step ', toString(step), '.'), "
 "event = 'alarm.moe_routing', concat('Expert routing imbalance alarm at step ', toString(step), "
 "'.'), event = 'alarm.indic_share', concat('Indic data share alarm at step ', toString(step), "
 "'.'), concat('Alarm recorded at step ', toString(step), '.')) AS Notice FROM (SELECT * FROM "
 "(SELECT * FROM run_events FINAL WHERE run_id = {run:String} AND kind = 'checkpoint' ORDER BY "
 'event_time DESC NULLS LAST, step DESC LIMIT 4) UNION ALL SELECT * FROM (SELECT * FROM run_events '
 "FINAL WHERE run_id = {run:String} AND kind = 'alarm' ORDER BY event_time DESC NULLS LAST, step "
 'DESC LIMIT 2) UNION ALL SELECT * FROM (SELECT * FROM run_events FINAL WHERE run_id = '
 "{run:String} AND kind = 'restart' ORDER BY event_time DESC NULLS LAST, step DESC LIMIT 2)) AS e "
 'LEFT JOIN (SELECT run_id AS metric_run_id, toInt64(step) AS metric_step, min(time) AS '
 'metric_time FROM metrics_raw WHERE run_id = {run:String} GROUP BY run_id, step) AS m ON e.run_id '
 '= m.metric_run_id AND e.step = m.metric_step ORDER BY step DESC')

TOKENS_PER_BYTE = ("SELECT step, concat(run_id, ' ', series) AS series, v AS value FROM (SELECT run_id, step, "
 "if(name = 'tokens_per_byte', 'all', replaceOne(name, 'tokens_per_byte_by_lang.', '')) AS series, "
 "value AS v FROM metrics_raw WHERE (name = 'tokens_per_byte' OR name LIKE "
 "'tokens_per_byte_by_lang.%') AND run_id = {run:String} AND value IS NOT NULL UNION ALL SELECT "
 "run_id, step, 'all' AS series, sumIf(value, name = 'train/scored_tokens') / sumIf(value, name = "
 "'train/utf8_bytes') AS v FROM metrics_raw WHERE name IN ('train/scored_tokens', "
 "'train/utf8_bytes') AND run_id = {run:String} AND run_id NOT IN (SELECT DISTINCT run_id FROM "
 "metrics_raw WHERE name = 'tokens_per_byte' AND run_id = {run:String}) GROUP BY run_id, step "
 "HAVING sumIf(value, name = 'train/utf8_bytes') > 0) ORDER BY step, series")

EXPERT_BALANCE = ('SELECT step, run_id, value FROM (SELECT step, run_id, value FROM metrics_raw WHERE name = '
 "'expert_load_imbalance' AND run_id = {run:String} AND value IS NOT NULL UNION ALL SELECT step, "
 "run_id, max(ratio) AS value FROM (SELECT run_id, step, splitByChar('.', name)[2] AS layer, "
 'if(avg(value) > 0, max(value) / avg(value), NULL) AS ratio FROM metrics_raw WHERE name LIKE '
 "'expert_load.%.%' AND run_id = {run:String} AND value IS NOT NULL GROUP BY run_id, step, layer) "
 'WHERE ratio IS NOT NULL AND (run_id, step) NOT IN (SELECT run_id, step FROM metrics_raw WHERE '
 "name = 'expert_load_imbalance' AND run_id = {run:String} AND value IS NOT NULL) GROUP BY run_id, "
 'step) ORDER BY step')

STEP_TIME = ('SELECT step, run_id, pace_value AS value FROM (SELECT step, run_id, coalesce(anyIf(value, name = '
 "'perf/step_ms'), anyIf(value, name = 'step_time_ms')) AS pace_value FROM metrics_raw WHERE name "
 "IN ('perf/step_ms', 'step_time_ms') AND run_id = {run:String} AND value IS NOT NULL GROUP BY "
 'run_id, step, rank) ORDER BY step')

COMPOSITION = ('SELECT dataset_version, stage, pack_id, domain, language, docs_in, docs_kept AS '
 'docs_after_clean, token_count, drop_rate_pct FROM shard_composition FINAL WHERE 0 ORDER BY '
 'stage, pack_id')

BUCKET_LOSS = ("SELECT bucket_step AS step, run_id, bucket_average AS value FROM "
                    "(SELECT intDiv(step, 100) * 100 AS bucket_step, run_id, avg(value) AS bucket_average "
                    "FROM metrics_raw WHERE name = 'loss_ntp' AND run_id = {run:String} "
                    "AND value IS NOT NULL GROUP BY run_id, bucket_step ORDER BY bucket_step)")

JOB_EVENTS = ("SELECT event, event_time, detail FROM run_events FINAL WHERE run_id = {run:String} "
              "AND source = 'v5-event' AND event IN "
              "('job.started', 'job.ended', 'job.requeued', 'job.held') "
              "ORDER BY event_time ASC NULLS LAST, event_key")

QUERIES = {
    'job_events': JOB_EVENTS,
    'tile_bpb': TILE_BPB,
    'tile_tokens': TILE_TOKENS,
    'tile_step': TILE_STEP,
    'tile_throughput': TILE_THROUGHPUT,
    'heldout_bpb': HELDOUT_BPB,
    'training_loss': TRAINING_LOSS,
    'training_loss_smooth': TRAINING_LOSS_SMOOTH,
    'heldout_loss': HELDOUT_LOSS,
    'tokens_per_second': TOKENS_PER_SECOND,
    'tokens_per_second_smooth': TOKENS_PER_SECOND_SMOOTH,
    'learning_rate': LEARNING_RATE,
    'notices': NOTICES,
    'bucket_loss': BUCKET_LOSS,
    'tokens_per_byte': TOKENS_PER_BYTE,
    'expert_balance': EXPERT_BALANCE,
    'step_time': STEP_TIME,
    'composition': COMPOSITION,
}
