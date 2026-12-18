# Reproducing Task 1 and Task 2

Use the scored Hugging Face download to reproduce the benchmark tables. To verify your own evaluation against an independent reference, use a `tastybench-dataset` bundle and a `tastybench-reproduction-reference` reference. Both workflows use [normalized rewards](METHODS_normalization_and_scoring.md).

## What is being reproduced?

Both workflows recompute Task 2 from saved normalized scores and Task 1 from saved rankings against those same scores. **Benchmark-table replay** checks the download’s file checksums and Plan bindings. **Independent-reference replay** additionally checks per-task metrics, aggregates, populations, and coverage against a separately prepared reference.

A new call to a selector/planner/executor is a different experiment. It is stochastic, potentially costly, and must be run at an explicitly fixed model/prompt/resource/task protocol. A passing synthetic test or cached arithmetic comparison does not establish fresh execution parity or public-release readiness.

## Benchmark evidence

The [93-task bank](RUN_SCOPE.md) has [Task 2 results](TASK2_RESULTS.md) and a [Task 1 comparison](TASK1_RESULTS.md) with 465 groups per selector. The scored download replays both tasks from the same normalized scores, the saved rankings from all six selectors, and the matching Plan hashes. The arithmetic replay does not establish fresh execution parity or certify an independent reference. [Approach diversity](APPROACH_DIVERSITY.md) uses the same plans and separate saved judge decisions.

## Inputs for independent-reference replay

Independent-reference replay requires:

1. `dataset.json`, `problems.jsonl`, `plans.jsonl`, and terminal `outcomes.jsonl`, with explicit version and SHA256 file checksums.
2. The exact saved Task 1 `PredictionRecord` rows, including selector configuration, variant/template/order, candidate set, and prediction-input binding. Failed/missing selections need an explicit coverage account, not silent omission.
3. Independent per-task/group and aggregate metrics. The reference binds normalized reward, the metric definition, full input content, the scored dataset hash and exact task list, predictions, seed, and bootstrap count. Rounded README values are not machine references.
4. Per-task normalization registries matched to the verifier’s metric, with direction and reference distribution or scale as applicable.
5. Enough fixed-role, task/image/data, grader, retry, prompt, and order provenance to determine whether the outputs belong to one comparable protocol.

A fresh checkout does not contain these inputs for the reported benchmark. The [scored Hugging Face release](#download-plans-from-hugging-face) provides plans and per-plan normalized rewards, without raw execution logs. A scored download can [reproduce the blog metrics](../README.md#reproduce-task-1-scores) from its plan rows and replay sidecar. This does not certify an independent reference. To try both tasks with only the checkout, generate the [synthetic fixture](#runnable-model-free-implementation-test) below.

## Score and replay a local bundle

Use this workflow if you have **your own** matching problem, plan, and outcome records in the [bundle schema](DATA_FORMAT.md#bundle-schema-and-hashes). From `projects/tastybench`, package those records into a new directory. Task 1 also needs saved predictions for those same problems and plans; reference replay needs an independent reference for the same inputs.

```bash
uv sync --frozen --extra dev
work=$(mktemp -d)
uv run --no-sync tastybench bundle \
  --problems /path/to/problems.jsonl --plans /path/to/plans.jsonl \
  --outcomes /path/to/outcomes.jsonl --label-state final \
  --dataset-version my-evaluation --output-dir "$work/dataset"
uv run --no-sync tastybench validate "$work/dataset"
uv run --no-sync tastybench score generation "$work/dataset" \
  --seed 0 --bootstrap 1000 --output "$work/task2.json"
uv run --no-sync tastybench score selection "$work/dataset" \
  --predictions /path/to/predictions.jsonl \
  --seed 0 --bootstrap 1000 --output "$work/task1.json"

uv run --no-sync python -m tastybench.reproduction \
  --dataset "$work/dataset" \
  --predictions /path/to/predictions.jsonl \
  --reference /path/to/reproduction-reference.json \
  --seed 0 --bootstrap 1000 --output "$work/replay.json"
```

The input paths in this example are placeholders for data you supply; `bundle` packages records, it does not generate grades.

Every output file/directory must be new. Match seed/bootstrap settings to the declared reference, not just the examples. Do not add `--allow-partial` to make final validation pass. Diagnostic mode remains explicitly provisional/blocked and cannot produce an overall two-task PASS.

`reproduction` verifies source/prediction/reference fingerprints, exact metric-definition/settings, per-task values, task/candidate population, selector coverage, and per-arm aggregates. Its comparison tolerance is fixed by the sealed reference (normally `1e-12`, capped at `1e-9` for cached metric replay); a caller override must match it exactly. Do not increase it or edit reference values without independent justification and a new reviewed reference. Confidence intervals are required and checked for every defined reference mean. Without an independent reference, values may be computed, but verification is not passed. Without Task 1 predictions, Task 1 is blocked and the overall two-task comparison cannot pass.

The reference has a self-seal (`reference_hash`) against accidental edits; it is not a signature against an operator able to reseal arbitrary input. Pin it independently with `--reference-sha256` when supplied by the released reference evidence. Keep the full reference schema and supported projection fields consistent with `tastybench/reproduction.py`; an unknown metric/extra field or an empty comparison scope is not silently ignored.

## Runnable model-free implementation test

The fixture generator supplies everything needed for this example: invented problems, plans, outcomes, content-bound predictions, and independently calculated expectations. Run from `projects/tastybench`. No access to the Hub, models, or benchmark inputs is needed after installing dependencies.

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

The fixture prints a reference seal for optional `--reference-sha256` pinning. It checks graded results, explicit failure floors, and complete-task exclusions with independently calculated synthetic expectations.

## Scoring rules

The complete-task cohort contains only tasks with candidate IDs 0–4 scored for every represented planner in the family. Scores include assigned floors; missing normalization and infrastructure failures are not zeros. Diagnostics report excluded tasks, but cannot certify a reference. Task 1 replay requires content-bound predictions for the exact scored cohort.

Task 2 replay checks best, mean, population standard deviation, and lexical method distance. Task 1 preserves ties and reports `picked_normalized_reward`; order replicas are averaged within task before bootstrapping. The scored benchmark download also carries saved judge counts for [approach diversity](APPROACH_DIVERSITY.md). The standalone strict reward-bundle replay does not compute those counts.

## Fresh reruns

Use the README commands for new selection or plan generation. Bundle new Task 2 plans with their original problems before prepared-task preflight. Audit feasibility alone supplies no performance label. [Harbor preflight](FULL_EXECUTION.md) validates the prepared tasks and role configuration without starting a run.

Do not run fresh calls into the canonical source directory, alter a frozen candidate plan after it was scored, or assume a stochastic public-provider/backend rerun will reproduce saved inputs byte for byte. Compare matched populations and declared uncertainty, with changed protocols labeled.

## Verification and agent rules

Run focused reproduction/data-integrity tests and then the full suite:

```bash
uv run --no-sync pytest -q tests/test_reproduction.py tests/test_reproduction_label_integrity.py tests/test_reproduction_reference_safety.py
uv run --no-sync pytest -q
uv run --no-sync black --check tastybench tests examples
uv run --no-sync isort --check-only tastybench tests examples
```

Follow `AGENTS.md`. No pushes, uploads, publication, source-run writes, or real model/execution calls are performed by cached reproduction or implied by these instructions.

## Download plans from Hugging Face

From `projects/tastybench`, use the Hugging Face CLI to download the available dataset files:

```bash
uv sync --frozen --extra dev --extra hf
uv run --no-sync hf download facebook/TastyBench \
  --repo-type dataset \
  --local-dir /tmp/new-tastybench-data
```

Without `--revision`, this uses the default branch. Use the [pinned revision in the README](../README.md#download-the-latest-plans) and accept the dataset’s access conditions. Run `python -m scripts.replay_scored_release` directly on the downloaded directory; no conversion to a scoring bundle is needed. The download contains the score evidence, saved selector rankings, and v3 approach counts used by that script. `tastybench validate`, `tastybench score`, and `tastybench.reproduction` expect the separate strict bundle format. `tastybench download` also expects a strict bundle and requires its explicit Hugging Face repository ID.
