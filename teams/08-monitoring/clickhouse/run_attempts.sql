-- ERA V5 Team 08: trainer attempts and rollbacks (#847, the Team 8 part of C13 in #819).
-- One row per attempt, written by `watch_jsonl.py` when it starts on a tagged `g8/metrics.jsonl` (see its docstring).
-- `attempt` is the attempt folder (`<job>.<restart>`), `rollback_count` the branch this attempt's rows are on
-- (`metrics_raw.branch`), `rollback_step` the newest rollback event's step (NULL with none), and `new_rollback` 1
-- when this attempt is a rollback. The branch is the count of the trainer manifest's `rollback_events`, except
-- that a rollback whose count did not go up (one to a checkpoint saved before the previous rollback, #1480 review
-- item 3) gets the run's highest branch + 1, and a crash resume its parent attempt's branch (`watch_jsonl.py`).
-- `attempt_id`, `parent_id`, `reason` and `start_step` copy the `attempt` block Team 5's trainer writes in
-- manifest.json (#1479), carried on each line as `written_by`, `parent_id`, `reason`, `start_step`. '' and NULL
-- for a file without it; `parent_id` is also '' when the trainer could not tell the parent (a legacy row), and
-- `reason` '' when it gave none (a growth or puzzle initializer starts a new stage and has no reason yet).

CREATE TABLE IF NOT EXISTS run_attempts
(
    run_id         LowCardinality(String),
    attempt        String,
    rollback_count UInt32,
    rollback_step  Nullable(UInt64),
    new_rollback   UInt8,
    source_file    String,
    first_seen     DateTime64(3, 'UTC'),
    attempt_id     String DEFAULT '',
    parent_id      String DEFAULT '',
    reason         LowCardinality(String) DEFAULT '',
    start_step     Nullable(UInt64)
)
ENGINE = MergeTree
ORDER BY (run_id, attempt);

-- For a table made by an earlier version of this file.
ALTER TABLE run_attempts ADD COLUMN IF NOT EXISTS attempt_id String DEFAULT '';
ALTER TABLE run_attempts ADD COLUMN IF NOT EXISTS parent_id String DEFAULT '';
ALTER TABLE run_attempts ADD COLUMN IF NOT EXISTS reason LowCardinality(String) DEFAULT '';
ALTER TABLE run_attempts ADD COLUMN IF NOT EXISTS start_step Nullable(UInt64);

-- `metrics_raw` with an `abandoned` flag. A row is abandoned when a later rollback cut it off: a rollback with a
-- higher count than the row's branch, to a step below the row's step. Example: attempt 1 (branch 0) trains to
-- step 1000 and the run rolls back to 500 (count 1): branch 0 rows above step 500 are abandoned, attempt 2's rows
-- (branch 1) are not. Grafana shows `abandoned = 0` for the run as it is, and the rest on request.
CREATE OR REPLACE VIEW metrics_branches AS
SELECT
    m.run_id AS run_id,
    m.step AS step,
    m.time AS time,
    m.name AS name,
    m.value AS value,
    m.rank AS rank,
    m.attempt AS attempt,
    m.branch AS branch,
    m.attempt_id AS attempt_id,
    toUInt8(c.has_cut = 1 AND m.step > c.cut_step) AS abandoned
FROM metrics_raw AS m
LEFT JOIN
(
    SELECT run_id, b AS branch, min(rollback_step) AS cut_step, toUInt8(1) AS has_cut
    FROM run_attempts
    ARRAY JOIN range(rollback_count) AS b
    WHERE new_rollback = 1
    GROUP BY run_id, branch
) AS c ON m.run_id = c.run_id AND m.branch = c.branch;
