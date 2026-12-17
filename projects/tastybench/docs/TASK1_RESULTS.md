# Task 1 results: selection and ranking

## Available final-bank results

**GPT-5.6 Sol, Muse Spark 1.2, Muse Spark 1.3, Muse Wonder, Opus 5.5, and Kimi-K3.1-Pro** each cover **465/465 matched planner–task groups** on 93 tasks: 85 AIRS-Bench, 70 MLGym, and 310 MLE-bench groups. All selectors used the pairwise-structured comparison with seed 0, both A/B orientations per pair, and one canonical whole-group presentation order. The transport and system prompt differ for Opus 5.5. Kimi-K3.1-Pro is distinct from the Kimi K3 model that generated plans.

| Selector | AIRS-Bench | MLGym | MLE-bench |
| --- | ---: | ---: | ---: |
| GPT-5.6 Sol | 35.3% | 61.4% | 41.3% |
| Muse Spark 1.2 | 29.4% | 54.3% | 39.0% |
| Muse Spark 1.3 | 28.2% | 60.0% | 41.9% |
| Muse Wonder | 35.3% | 61.4% | 41.0% |
| Opus 5.5 | 37.6% | 64.3% | 47.1% |
| Kimi-K3.1-Pro | 34.1% | 58.6% | 41.3% |
| Uniform-random pick (ties included) | 25.4% | 58.3% | 41.1% |

[Aggregate metrics and source hashes](../assets/task1_final_bank_pairwise_summary.json) · [AIRS-Bench plot](../assets/task1_final_bank_airsbench.png) · [MLGym plot](../assets/task1_final_bank_mlgym.png) · [MLE-bench plot](../assets/task1_final_bank_mlebench.png).

In the metric panels, markers identify the **selector model** and the horizontal axis identifies the **source planner**. The y-axis ranges vary by family so nearby points are easier to distinguish; use the labeled values, not visual distance, for cross-family comparisons. The legend gives coverage, and the coverage panel appears only when coverage is incomplete. In the picked-slot panel, rows are presentation slots and columns are source planners grouped by selector; cells show pick counts. Execution scores come from [task-specific verification and normalization](METHODS_normalization_and_scoring.md#planner-selector-and-scoring-roles) or from the documented floor rules. Task 1 uses the same [score labels](RUN_SCOPE.md#score-evidence) as Task 2.

## Selector transport

GPT-5.6 Sol, Muse Spark 1.2, Muse Spark 1.3, and Muse Wonder used the provider Responses API. Opus 5.5 used the Claude CLI with the generic system prompt “You are a helpful assistant,” safe mode, and ten disallowed tools. The driver extracted a JSON object from surrounding response text when needed; the source records this as `json_repaired`. This count does not establish that the extraction changed any ranking.

| Family | Recorded CLI calls | JSON extractions | Retried calls |
| --- | ---: | ---: | ---: |
| AIRS-Bench | 1,701 | 1,699 (99.9%) | 1 |
| MLGym | 1,422 | 1,399 (98.4%) | 22 |
| MLE-bench | 6,201 | 6,189 (99.8%) | 1 |
| **Total** | **9,324** | **9,287 (99.6%)** | **24** |

The [aggregate asset](../assets/task1_final_bank_pairwise_summary.json) includes these counts per family. The CLI driver is not part of the package. Offline replay verifies the saved placements and metrics, but `tastybench select` does not reproduce the Opus inference setup.

## Metrics and denominators

A uniform random pick is equally likely to select any of the five scored ideas. Write `k` for the number tied for best, `best` for the highest reward, and `mean` for the group's average reward. Ranking baselines use a uniform random permutation of all five ideas.

| Metric | Range | Expected random baseline |
| --- | --- | --- |
| Hit@1 (a tie for best counts) | `[0, 1]` | `k/5` |
| Picked normalized reward | `[0, 1]` | `mean` |
| Regret (lower is better) | `[0, 1]` | `best − mean` |
| Kendall’s τ-b | `[-1, 1]` | `0` |
| Spearman’s ρ | `[-1, 1]` | `0` |
| Pairwise agreement | `[0, 1]` | `0.5` |

**Hit@1** tells us how often the selector finds a best idea, counting ties. **Picked reward** tells us how good the choice was in absolute terms, and **regret** tells us how much reward it left on the table. A near miss and a poor pick both score zero on Hit@1, but their regrets can be very different. **Kendall’s τ-b**, **Spearman’s ρ**, and **pairwise agreement** assess the full ordering: agreement with ties, agreement in rank positions, and the fraction of unequal-reward pairs ordered correctly, respectively.

Average each baseline over the same groups on which its metric is defined. Ranking metrics are undefined on all-tied groups; Hit@1, picked reward, and regret remain defined there. Reports expose the six values in `random_baselines` per group and per aggregate; the saved-results summary includes each baseline’s `mean` and denominator `n`. `chance_hit_at_1` is the Hit@1 baseline. The sealed reference compares the declared metric projection, not the additional baseline fields. See the [metric definitions](METHODS_normalization_and_scoring.md#6-task-1-metric-definitions-and-ties). The summary also reports non-all-tied and unique-top results, coverage, and picked-position counts.

Pick-flip rate is undefined with one whole-group order. A/B control inside each pair does not establish robustness to whole-group permutations. The matched point estimates do not establish statistically meaningful differences between selectors.

## MLE-bench by task difficulty

Use the [pinned upstream tiers](../scripts/mlebench_groups.json) and the [retained task list](../assets/release_tasks.json). Low, Medium, and High contain 21, 32, and 9 tasks, or 105, 160, and 45 planner–task groups per selector. Hit@1, chance, picked reward, and regret use all those groups. Kendall’s τ-b, Spearman’s ρ, and pairwise agreement use 94, 118, and 31 groups respectively; the excluded ranking-only groups have five tied rewards.

| Tier | Selector | Hit@1 | Tie-aware chance | Picked reward | Regret ↓ | Kendall’s τ-b | Spearman’s ρ | Pairwise agreement |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Low | GPT-5.6 Sol | 36.2% | 33.0% | 0.458 | 0.200 | 0.090 | 0.094 | 55.2% |
| Low | Muse Spark 1.2 | 31.4% | 33.0% | 0.424 | 0.234 | 0.056 | 0.082 | 53.2% |
| Low | Muse Spark 1.3 | 36.2% | 33.0% | 0.436 | 0.222 | -0.019 | -0.016 | 48.7% |
| Low | Muse Wonder | 39.0% | 33.0% | 0.426 | 0.231 | 0.037 | 0.045 | 51.3% |
| Low | Opus 5.5 | 44.8% | 33.0% | 0.447 | 0.211 | 0.144 | 0.177 | 57.3% |
| Low | Kimi-K3.1-Pro | 33.3% | 33.0% | 0.429 | 0.229 | 0.036 | 0.049 | 51.5% |
| Medium | GPT-5.6 Sol | 43.1% | 43.6% | 0.167 | 0.104 | 0.045 | 0.046 | 53.7% |
| Medium | Muse Spark 1.2 | 42.5% | 43.6% | 0.162 | 0.109 | 0.019 | 0.021 | 51.8% |
| Medium | Muse Spark 1.3 | 42.5% | 43.6% | 0.159 | 0.112 | 0.027 | 0.032 | 52.1% |
| Medium | Muse Wonder | 40.0% | 43.6% | 0.147 | 0.124 | -0.004 | -0.007 | 49.6% |
| Medium | Opus 5.5 | 47.5% | 43.6% | 0.162 | 0.109 | 0.073 | 0.083 | 53.9% |
| Medium | Kimi-K3.1-Pro | 43.1% | 43.6% | 0.138 | 0.133 | 0.044 | 0.050 | 52.6% |
| High | GPT-5.6 Sol | 46.7% | 51.1% | 0.287 | 0.137 | 0.030 | 0.046 | 53.0% |
| High | Muse Spark 1.2 | 44.4% | 51.1% | 0.282 | 0.143 | -0.023 | -0.023 | 49.5% |
| High | Muse Spark 1.3 | 53.3% | 51.1% | 0.293 | 0.132 | 0.098 | 0.122 | 56.9% |
| High | Muse Wonder | 48.9% | 51.1% | 0.253 | 0.172 | 0.015 | 0.030 | 51.9% |
| High | Opus 5.5 | 51.1% | 51.1% | 0.273 | 0.151 | 0.007 | 0.002 | 49.9% |
| High | Kimi-K3.1-Pro | 53.3% | 51.1% | 0.291 | 0.133 | 0.087 | 0.104 | 55.6% |

To reproduce the split, join the verified pairwise-structured rows to the retained tier mapping by `task_id`, keep all five source planners, and take the mean within `(tier, selector)` over the groups where that metric is defined. Combine the tier means using each metric’s group counts to recover the pooled MLE-bench estimates. The tiers describe different task sets; the displayed differences are descriptive.

## Reproduce the reported scores

From `projects/tastybench`, use the [pinned scored Hugging Face release](https://huggingface.co/datasets/facebook/TastyBench/commit/6fb9adcc976c3566e65396d776cfd1911eeebc10) and its checksummed replay inputs:

```bash
uv run --no-sync python -m scripts.replay_scored_release /tmp/new-tastybench-data \
  --task 1 --table --output /tmp/tastybench-task1-replay.json
```

The replay compares all six selectors’ single-order rankings with the final rewards for the same five plans per group. The original rankings are in `replay.jsonl`; `replay_task1_kimi_k31_pro.jsonl` adds Kimi-K3.1-Pro. Readers without selector-extension support still replay the original five. It does not make model calls. The manifest binds report inputs by checksum, and the rankings are joined to all five Plan hashes. This verifies arithmetic, not the exact model-request bytes or an independent scoring-bundle reference.
