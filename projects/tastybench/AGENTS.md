# Using TastyBench

This guide is for users and agents running the standalone package from a RAM checkout. Run commands from `projects/tastybench`. Start with the [README](README.md) for benchmark tasks, metrics, and examples. You do not need private infrastructure or model credentials to score local data or replay saved results.

## Quick start: run both tasks without model calls

Offline scoring supports Python 3.10+. The fixture generator creates a synthetic scoring bundle at `$work/fixture/dataset` and saves matching predictions and a reference beside it. Run these commands together from `projects/tastybench`:

```bash
uv sync --frozen --extra dev
work=$(mktemp -d)
uv run --no-sync python examples/reproduction_fixture.py "$work/fixture"

uv run --no-sync tastybench validate "$work/fixture/dataset"
uv run --no-sync tastybench score generation "$work/fixture/dataset" \
  --output "$work/task2.json"
uv run --no-sync tastybench score selection "$work/fixture/dataset" \
  --predictions "$work/fixture/predictions.jsonl" --output "$work/task1.json"
uv run --no-sync python -m tastybench.reproduction \
  --dataset "$work/fixture/dataset" \
  --predictions "$work/fixture/predictions.jsonl" \
  --reference "$work/fixture/reference.json" \
  --seed 0 --bootstrap 1000 --output "$work/replay.json"
```

Expect `T1=pass T2=pass` from the replay. It checks the scoring implementation on invented data, not the reported benchmark results. Dependency installation may require network access; these scoring commands do not call models.

## Score your own records

A fresh checkout comes with the fixture generator, not a scoring bundle for the 93-task benchmark. For downloaded benchmark labels and rankings, use the [offline replay commands](README.md#reproduce-task-1-scores) rather than strict bundle validation. For your own labeled problems and plans, see [how to build and score a bundle](docs/REPRODUCTION.md#score-and-replay-a-local-bundle). The downloaded scores and replay sidecar are sufficient to reproduce the benchmark tables, but are not a strict scoring bundle. `--allow-partial` is for diagnostics, not benchmark verification.

## Download the latest plans

```bash
uv sync --frozen --extra dev --extra hf
uv run --no-sync hf download facebook/TastyBench \
  --repo-type dataset \
  --local-dir /tmp/new-tastybench-data
```

Without `--revision`, this downloads from the default branch. Use the [revision pinned in the README](README.md#download-the-latest-plans) to reproduce the reported tables. Use an account with dataset access and accept its access conditions. The scored export includes normalized rewards in the plan shards and a replay sidecar. A plans-only revision cannot be scored.

## Run models only when requested

- **Make new plans, audit them, or rank saved plans:** the `generate`, `audit`, and `select` commands call the provider you configure. See the [model workflow examples](README.md#task-1-rank-ideas-with-your-planner-model). Record the model, provider, prompt settings, and, for selection, order count and seed. Use only a provider authorized for the data. A nondefault HTTPS endpoint also requires `--approved-host` with its exact hostname. Supply credentials through environment variables, not configuration text, prompts, logs, or output files.
- **Preflight plan execution:** follow [task preparation](docs/TASK_ADAPTERS.md) and the [Harbor preflight guide](docs/FULL_EXECUTION.md). Supply a prepared task spec and role configuration, then use `run-trial` or `run-fleet` to validate the run configuration without launching trials.

When reporting results, include the inputs used, the command, the result path, and whether the run was a synthetic check, a replay of saved results, or fresh model inference or execution.
