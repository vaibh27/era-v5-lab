-- Table `data_run_parts`: one row per part of a data run (Team 02's stream_v1.py), the latest snapshot of its store files
-- (claims/<part>.json, state/<part>.json, done/<part>.json) and its queue entry. Loaded by data_run/load_data_run.py.
-- A newer load replaces the row (ReplacingMergeTree on loaded_at); query it with FINAL.
-- No host, path, URL or error-text columns: a worker is its stream_v1 worker id, and a failure keeps no message.

CREATE TABLE IF NOT EXISTS data_run_parts
(
    run_id         LowCardinality(String),
    part           String,
    worker         String,
    status         LowCardinality(String),        -- waiting | in_progress | done | failed
    stage          LowCardinality(String),        -- stream_v1 state status: downloading, downloaded, processed, uploaded, failed, or ''
    attempt        UInt32,
    files          UInt32,
    bytes_in       UInt64,                        -- the part's raw bytes (queue), counted once the download finished
    queue_bytes    UInt64,                        -- the part's raw bytes in the queue, whatever its state
    tokens_out     UInt64,                        -- done marker counts.tokens
    docs_out       UInt64,                        -- done marker counts.docs
    claimed_at     Nullable(DateTime64(3, 'UTC')),
    downloaded_at  Nullable(DateTime64(3, 'UTC')),
    done_at        Nullable(DateTime64(3, 'UTC')),
    failed_at      Nullable(DateTime64(3, 'UTC')),
    loaded_at      DateTime64(3, 'UTC') DEFAULT now64(3, 'UTC')
)
ENGINE = ReplacingMergeTree(loaded_at)
ORDER BY (run_id, part);
