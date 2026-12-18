# Final Task 2: generation results

The final scored bank contains **93 tasks, 465 planner–task groups, and 2,325 scored plans**. Each of the five planners covers the same 17 AIRS-Bench, 14 MLGym, and 62 MLE-bench tasks.

Of the **2,065 plans that passed the initial audit**, **1,486 were marked completed (72.0%)**. The other **579 received zero**: **293 timed out** and **286** had other terminal outcomes. The **260** initial audit exclusions also received zero. Among completed runs, **1,474** have measured rewards and **12** received zero for a missing or invalid submission. Task 1 and Task 2 use the same score labels. See [coverage and score evidence](RUN_SCOPE.md#score-evidence).

GPT-5.6 Sol served as auditor, executor, and reviewer. Task-specific verification code, not a model, graded submissions. The recorded benchmark used Harbor’s shared verifier environment.

## Metrics and limits

Compute each metric per task, then average it over the same tasks for each planner and family:

| Metric | Per-task calculation | Range |
| --- | --- | --- |
| Best-of-five reward | Highest normalized reward among the five scored ideas | `[0, 1]` |
| Mean-of-five reward | Arithmetic mean of the five rewards | `[0, 1]` |
| Within-group reward spread | Population standard deviation of the five rewards | `[0, √6/5]` (about `[0, 0.490]`) |
| Lexical method diversity | Mean pairwise Euclidean distance between L2-normalized word-trigram vectors of the proposed methods | `[0, √2]` |

**Mean best-of-five** tells us how strong the best idea in a batch tends to be: one standout can lift it. **Mean-of-five** tells us how good a typical idea is, and **within-group reward spread** tells us how consistent the five ideas are on the same task. A small spread can mean the ideas are uniformly strong or uniformly weak, so it is most informative alongside the mean.

There is no built-in random baseline for generation: these metrics do not change when the same ideas are reordered. A numerical baseline needs a specific reference planner or sampling pool. [Judged approach diversity](APPROACH_DIVERSITY.md) is `K/N` (range `[0.2, 1]` for five judged ideas) and uses two separately recorded v3 judge passes over the full 93-task bank.

[Aggregate scores and evidence hashes](../assets/task2_final_summary.json) preserve all four metrics and the `execution_coverage` counts for each family and the full bank. The [main README](../README.md#task-2--generation) gives best-of-five. These point estimates do not establish confidence intervals, planner separation, or parity for fresh execution. Do not pool task families without an explicit weighting rule. See [Task 1 results](TASK1_RESULTS.md) and [judged approach diversity](APPROACH_DIVERSITY.md) for their own measurements.

## MLE-bench by task difficulty

All five planners are evaluated on the same 21 Low, 32 Medium, and 9 High tasks, with five scored plans per planner–task group. The tier labels come from the [pinned upstream mapping](../scripts/mlebench_groups.json), intersected with the [retained task list](../assets/release_tasks.json). Assigned zero scores are included in reward statistics.

| Tier | Planner | Mean best-of-five | Mean-of-five | Reward standard deviation | Lexical method diversity |
| --- | --- | ---: | ---: | ---: | ---: |
| Low | GPT-5.6 Sol | 0.719 | 0.508 | 0.185 | 1.368 |
| Low | Kimi K3 | 0.695 | 0.494 | 0.199 | 1.386 |
| Low | Muse Spark 1.2 | 0.516 | 0.314 | 0.172 | 1.393 |
| Low | Muse Spark 1.3 | 0.619 | 0.350 | 0.237 | 1.398 |
| Low | Muse Wonder | 0.741 | 0.479 | 0.226 | 1.393 |
| Medium | GPT-5.6 Sol | 0.297 | 0.174 | 0.102 | 1.376 |
| Medium | Kimi K3 | 0.356 | 0.179 | 0.126 | 1.394 |
| Medium | Muse Spark 1.2 | 0.178 | 0.095 | 0.055 | 1.386 |
| Medium | Muse Spark 1.3 | 0.247 | 0.158 | 0.071 | 1.397 |
| Medium | Muse Wonder | 0.277 | 0.167 | 0.091 | 1.383 |
| High | GPT-5.6 Sol | 0.462 | 0.334 | 0.099 | 1.377 |
| High | Kimi K3 | 0.366 | 0.249 | 0.097 | 1.381 |
| High | Muse Spark 1.2 | 0.377 | 0.198 | 0.181 | 1.389 |
| High | Muse Spark 1.3 | 0.507 | 0.294 | 0.159 | 1.394 |
| High | Muse Wonder | 0.409 | 0.267 | 0.124 | 1.391 |

| Tier | Generated plans | Passed initial audit | Completed among audit-passing | Timeouts |
| --- | ---: | ---: | ---: | ---: |
| Low | 525 | 473 | 359/473 (75.9%) | 45 |
| Medium | 800 | 670 | 416/670 (62.1%) | 148 |
| High | 225 | 194 | 127/194 (65.5%) | 37 |

To reproduce the split, use the `mlebench_by_difficulty` breakdown in the offline replay. Each tier averages over tasks within a planner. The weighted tier means recover the published MLE-bench aggregates. [Judged approach diversity](APPROACH_DIVERSITY.md) uses the same task bank but groups methods under the v3 rubric instead of measuring wording distance.

## Reproduce the saved reduction

From `projects/tastybench`, use the scoring shards and replay inputs from the Hugging Face download:

```bash
uv run --no-sync python -m scripts.replay_scored_release /tmp/new-tastybench-data \
  --task 2 --table --output /tmp/tastybench-task2-replay.json
```

This recomputes every reported group metric and planner aggregate from the saved normalized labels and Plan text. It does not run the executor, invoke graders, or derive new normalization references. The full JSON adds per-planner and difficulty breakdowns, execution coverage, and approach-diversity statistics. See [replay and its requirements](REPRODUCTION.md).
