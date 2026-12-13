# D5.9 — Security & reliability (operator notes)

Minimal hardening of five P1 issues from D5.8. No training, no threshold change, no rewrite of stored `predictions.csv`, no Mongo writes, no startup-cleanup change.

## Behaviour after D5.9

### API errors (`POST /external-fraud/predict`)

Invalid bodies return HTTP **422** with code `validation_error` and a **generic** message. Details may name a **field**, never the submitted cell. Datetime parse failures use `message: invalid_value` rather than the raw string.

### CSV export (analytics)

Text cells `merchant` and `category` that start with `=`, `+`, `-`, or `@` (or a leading tab/CR) are prefixed with `'` so spreadsheets do not execute them as formulas. Numeric `amt` / `risk_score` / `row_index` are unchanged.

### Batch lock (`.batch.lock`)

The lock records `dataset_id` and `pid=`. A lock whose owner is **alive or unknown** cannot be removed, including with `force=true`. `force=true` may clear a lock only when the PID is **confirmed dead** (or `pid<=0`). Different datasets are not serialised by this file lock.

**Windows:** liveness uses `OpenProcess`, not `os.kill(pid, 0)` (the latter can hang on some invalid PIDs). A lock **without** a `pid=` line is treated as live (legacy / uncertain) — recover by stopping the process and deleting the file, or wait until the owner dies and then `force=true` if a PID is present.

### Evaluation lock (`.evaluation.lock`)

Same PID policy as batch. Two evaluations of the **same** dataset cannot run together. Other datasets are not blocked. The lock is always released in `finally` (including exceptions). Atomic report/CSV write and `force` archive are unchanged.

### Evaluation memory

At most **50_000** scored rows with valid 0/1 labels are loaded for exact metrics. Above that, evaluation fails with a clear error and writes **no** report. Predictions are not recomputed. There is no silent metric approximation.

## Remaining limits (unchanged)

- HTTP batch is still synchronous (Starlette ~600 s).
- `DATASET_IMPORTS_CLEAN_ON_STARTUP` still wipes import directories when enabled.
- No API authentication.
- Uncertain PID → treat as alive (prefer a stuck demo over two concurrent batches).
- No `predictions.csv` on disk under `data/` at D5.9 verification time (imports are ephemeral).
