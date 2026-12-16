# Plan analysis: selected population, definitions, and reproduction

The figures use the **benchmark bank: 2,325 plans on 93 tasks** (AIRS 17/425, MLGym 14/350, MLE 62/1,550). This includes every generated plan on a retained task, even if rejected by the auditor. See [RUN_SCOPE.md](RUN_SCOPE.md).

Use `--prefiltered-bank` for an already selected input; it verifies the exact MLE-bench complement of the 13 exclusions against the pinned tiers. Otherwise the analyzer validates the full supplied inventory before applying the explicit scope.

## Source, validation, and selection

The analysis reads the three families' `plan_manifest.json`, `audit_manifest.json`, and the Plan JSONs explicitly named by generation records. It does not scan trial trees, inspect model logs, call models, or alter source plans/audits. Supply the read-only canonical bank as `--bank`.

Validate the supplied bank before aggregation:

- Complete declared task × planner × candidate identities, with no duplicates and one matching audit per plan.
- Same five-field Plan hash in generation, audit, and parsed Plan content.
- Known, consistent audit outcomes. Under `--prefiltered-bank`, the analyzer counts the selected audit rows and checks any MLE manifest header discrepancy against the explicit task scope.
- Contained input paths, pinned complete upstream Low/Medium/High mapping, and unchanged source hashes on reread.

In regular mode the CLI removes only the explicitly excluded IDs after source validation. In prefiltered mode it verifies they are already absent and reports no new removals.

The aggregate JSON records the selection definition/hash, source and excluded counts, six manifest hashes, and full source inventory hash. Its selected tier mapping and all per-task statistics omit excluded tasks. The raw upstream mapping remains provenance via its hash. No Plan content, provider responses, or original auditor reasons are exported.

## Metric definition lock

- **Feasible (%):** `100 × n(audit outcome == feasible) / n(generated plans on selected tasks)` within a planner/task, planner/family, or planner/MLE-tier group. Rejected/unsafe/error plans on retained tasks stay in the denominator. This is an audit-pass rate, not execution success.
- **Words:** whitespace-separated words over `problem_statement`, `proposed_method`, all `steps`, `expected_effect`, and `references`; no JSON keys. This measures text length, not model-token usage.
- **Steps:** `len(plan.steps)`, not executor invocations or retries.
- **Medians:** over individual retained plans, not medians of task medians.
- **Per-task cells:** five plans per planner/task, so feasibility has 20-point resolution. The heatmap enumerates all **93 selected tasks and five planners**, not a relevance-sampled subset.
- **MLE complexity:** pinned upstream tiers; retained tiers are **Low 21 / Medium 32 / High 9**, totaling 62 tasks and 1,550 plans.

The audit manifests identify GPT-5.6 Sol and the source prompt ID `planner_auditor_v2`, packaged as [`auditor_screen_plan.md`](../tastybench/prompt_templates/auditor_screen_plan.md). Safety flags cover signals such as a plan requesting hidden evaluation data or attempting to manipulate the grader. They block admission separately from feasibility. The auditor records underspecified decisions as advisory evidence. The analysis uses those recorded judgments without rerunning admission or feasibility checks. Independent enumeration matched the identity, hashes, and retained-plan aggregates.

## Recomputed observations

- Feasibility: MLGym **342/350 (97.71%)**, AIRS **386/425 (90.82%)**, MLE **1,337/1,550 (86.26%)**. Across the 93 tasks: 258 infeasible audits and two safety flags. AIRS remains lowest for GPT-5.6 Sol; MLE is lowest for the other four planners.
- Family-wide MLGym/AIRS/MLE medians: **595/671/688 words**, **13/14/16 steps**.
- Strict word ordering holds for three of five planners. Kimi breaks it at **794/935/906 words**, and Wonder at **690.5/769/760 words**.
- Strict step ordering holds for four of five planners; Wonder ties at **15/15/16 steps**.
- Length and audit feasibility do not establish stronger ideas, intrinsic difficulty, or execution quality.

## Reproduce

From `projects/tastybench`, use a new output directory outside the read-only bank:

```bash
uv sync --frozen --extra dev --extra analysis
uv run --no-sync python scripts/analyze_plans.py \
  --bank "$TASTYBENCH_PLAN_BANK" \
  --mle-groups scripts/mlebench_groups.json \
  --scope scripts/plan_scope.json \
  --prefiltered-bank \
  --output-dir /tmp/new-tastybench-plan-analysis
```

The command emits three PNG/SVG plot pairs, `plan_analysis_summary.json`, and `release_tasks.json`; it refuses an existing output directory. Plotting is optional and does not affect offline scoring imports. Verify scope and corrupt-input behavior with:

```bash
uv run --no-sync pytest -q tests/test_plan_analysis.py
```

Future exclusions need a new explicit scope and regenerated statistics/figures. Never remove rows from a source manifest to bypass full-source validation, and never assign capacity-excluded tasks planner-fault zeros.

## Evaluation is separate

Execution metrics in the [Task 2 report](TASK2_RESULTS.md) use the benchmark’s [score labels](RUN_SCOPE.md#score-evidence). [Task 1](TASK1_RESULTS.md) evaluates selection separately, and [approach diversity](APPROACH_DIVERSITY.md) covers the same 93-task bank in each v3 judge pass. Descriptive feasibility is not execution success.
