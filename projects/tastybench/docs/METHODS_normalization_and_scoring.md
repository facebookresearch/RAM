# Normalization and scoring for TastyBench

TastyBench scores plans on execution-derived **normalized reward** and measures idea-set breadth separately with **approach diversity**. Labels, failure attribution, and candidate cohorts are explicit.

## 1. From research ideas to measured outcomes

For each task, a planner proposes five research ideas and writes an ordered implementation plan for each. **The idea specifies the method; the plan specifies how to test it.** A detailed plan fixes consequential choices, while letting the executor solve routine engineering problems. The reviewer checks that implementation stays faithful to the proposed method. Task-specific verification code grades the submitted artifact and returns the raw metric.

The protocol mirrors a core AI research workflow: propose a method under real constraints, implement it, and measure its outcome against a specified target. This gives direct evidence about task performance. Expert judgments, conference decisions, and citations can be informative about other aspects of research, but they do not directly measure that outcome. The reward remains conditional on the implementation pipeline, task, and budget; it is not a general measure of scientific merit.

**Verifier provenance.** The benchmark results record Harbor’s shared verifier mode for the rows marked completed.

The same per-plan normalized reward is used for Task 1 and for Task 2’s execution-quality metrics. Task 2 also measures diversity from the proposed methods:

- **Task 1 — selection:** can a selector choose/rank plans in agreement with their execution-derived outcomes? The selector receives the original problem and plans, not outcome labels.
- **Task 2 — generation:** how well do the generated ideas perform when implemented, and how varied are the proposed methods? Normalized reward measures execution quality; lexical and judged diversity describe different aspects of the methods.

The initial auditor asks whether the plan can plausibly run within five hours and the task’s submission-size cap, using installed packages, no internet, and no pretrained checkpoints. A plausible compliant fallback can pass. Attempts to access hidden evaluation data or interfere with grading trigger a separate safety rejection. Underspecified experimental decisions are advisory. The pass rate measures compatibility with these constraints as judged by the auditor.

## 2. Why the axis is `normalized_reward`

Raw task metrics differ: accuracy, F1, loss, retrieval scores, RL return, and competition metrics cannot be averaged meaningfully without a declared task-specific transformation.

Use **`normalized_reward ∈ [0,1]`, higher is better**. Apply the task’s declared normalization to its trusted verifier output. A reference percentile compares the raw metric against the declared distribution in the declared direction; ties are not wins. Do not silently substitute a baseline or target for that distribution.

### Registry normalization kinds

| `normalization.kind` | Formula | Source family |
| --- | --- | --- |
| `leaderboard_percentile` | fraction of references strictly beaten in the declared metric direction | MLE-bench |
| `identity_clamped01` | `clamp(raw_score, 0, 1)` | AIRS-Bench: its grader already maps estimated worst → 0 and optimal → 1 |
| `symmetric_baseline_magnitude` | `clamp(0.5 + 0.5 * raw_delta / scale, 0, 1)` | MLGym |

`leaderboard_percentile` is the default when no normalization block is specified. Unknown kinds must raise; invalid or nonpositive MLGym scales must not be used. Scores and reference values must use the same raw metric; the declared direction determines which values count as beaten.

These transformations are **nondecreasing**, not necessarily strictly increasing. They do not reverse order, but clamping can collapse distinct raw outcomes into endpoint ties, and a discrete percentile can tie scores between reference entries. The claim that all raw-score rankings remain strictly exact would be too strong. Cross-family means remain conditional on the chosen normalization; they are not an assertion that equal numeric scores have identical scientific utility.

## 3. Deriving the MLGym floor

MLGym's sealed grader computes a signed baseline-relative delta over its scored metrics. Metric keys are matched case-insensitively; nuisance keys `time` and `reward std` are skipped.

For each scored metric with baseline `b` and achieved value `a`:

```text
missing achieved metric:       contribution = -abs(b)
lower-is-better scored metric: contribution = b - a
higher-is-better metric:       contribution = a - b
raw_delta = sum(contributions)
scale = sum(abs(b)) over the same scored baseline metrics
```

Therefore:

```text
empty submission: raw_delta = -scale → normalized_reward = 0
baseline parity:  raw_delta = 0      → normalized_reward = 0.5
symmetric upper:  raw_delta = +scale → normalized_reward = 1
```

The lower anchor comes from the grader's empty-submission penalty, not an invented constant. It is **not a universal lower bound on raw performance**: a submission can perform worse than an empty one, so both ends are clamped. The symmetric upper anchor is a design choice, not a guarantee that every task can attain it. Tasks with ceilings below `+scale` cannot reach 1 under this mapping.

## 4. Three-valued score semantics

A per-plan entry distinguishes missing evidence from a measured or assigned floor:

- **`float`**: use the normalized grader outcome.
- **`0.0`**: assign the normalized task floor for an ideation/plan failure. A genuinely graded zero is numerically the same, so retain status/provenance to distinguish it.
- **`None`**: exclude from aggregation because the plan was not exercised or its result cannot be placed in the declared normalization registry. Never interpret exclusion as successful execution or a bad plan score.

### Evidence-based infrastructure predicate

```text
is_infrastructure_failure(status, n_executor_steps) =
    status in {"aborted-runtime-error", "launch-error"}
    and n_executor_steps == 0
```

Zero recorded executor steps indicate infrastructure failure for these statuses. A missing step count also excludes the row but is reported as unknown, not as confirmed zero. One or more recorded calls assigns the floor under this attribution convention, which is not causal proof about each failure.

### Why timeouts are plan faults

A reviewed-execution timeout receives **floor `0.0`**, including a known timeout at zero steps. This rule assumes the executor budget was disclosed and enforced. Timeouts in environment setup or the auditor call are infrastructure failures, not executor-budget failures; known separate-verifier failures are excluded as well.

### Outcome-to-score table

| Evidence | Score |
| --- | --- |
| Completed, finite normalized reward backed by valid grading evidence | that normalized value |
| Grading-failure marker, even with a recorded normalized zero | `None` in standalone scoring: missing grade evidence |
| Completed without a normalized reward or confirmed submission fault | `None`: missing grading evidence |
| Confirmed missing or invalid submission after execution (`submission_failure`) | `0.0`: submission-fault floor, not a measured grade |
| Infeasible, safety flag, noncompliance, taxonomy gap, or timeout | `0.0` |
| Runtime/launch failure with zero/absent executor steps | `None` |
| Runtime/launch failure with at least one executor step | `0.0` |
| Audit excluded because the auditor judged infeasible or unsafe | `0.0` |
| Audit call failed (`auditor_error`), no model judgment | `None` |
| Known separate-verifier infrastructure failure (`verifier-error`) after reviewed execution | `None`; preserve positive executor invocation counts |
| Unknown status or ambiguous audit classification | reject rather than invent a score |

Of the **2,065 plans that passed the initial audit**, **1,486 were marked completed (72.0%)**. The other **579 received zero**: **293 timed out** and **286** had other terminal outcomes. The **260** initial audit exclusions also received zero. Among completed runs, **1,474** have measured rewards and **12** received zero for a missing or invalid submission. Task 1 and Task 2 use the same score labels. See [coverage and score evidence](RUN_SCOPE.md#score-evidence).

## 5. Task 2 metric definitions

For one `(family, planner, problem)` group, let `s_i` be the assigned score and `G = {i : s_i is not None}`. **G includes assigned floor zeros**, not just completed grader-scored trials.

| Metric | Per-task calculation | Range with five scored ideas |
| --- | --- | --- |
| Best-of-five reward (`max_of_n`) | Highest reward in G | `[0, 1]` |
| Mean-of-five reward (`mean_of_n`) | Arithmetic mean in G | `[0, 1]` |
| Within-group reward spread (`stdev_of_n`) | Population standard deviation in G (`ddof=0`) | `[0, √6/5]` (about `[0, 0.490]`) |
| Lexical method diversity (`diversity_of_n`) | Mean pairwise Euclidean distance between L2-normalized word-trigram vectors for ideas in G | `[0, √2]` |
| `n` | Number of generated ideas in the group before excluding unscored ideas | 5 in the reported bank |

If G is empty, the score metrics are undefined (`None`), not zero. Diversity is also undefined with fewer than two retained ideas. The inspected source uses **group-local L2-normalized bag-of-word trigrams of `proposed_method`** and mean Euclidean distance; it is a lexical diversity measure, not a semantic embedding or expert novelty judgment. Other diversity measures require their own explicit protocol.

Average each per-task metric within a planner and family. `mean_max_of_n` captures how strong the best candidate is; mean-of-five captures the typical candidate’s reward. Spread captures variation within a task, so read it with the mean to distinguish a uniformly strong batch from a uniformly weak one. Lexical distance captures wording differences; judged approach diversity groups methods separately. Generation has no built-in random baseline: reordering the same five ideas changes none of the four calculations, and it leaves `K/N` unchanged for a fixed partition. A judge may still group differently when the presentation order changes. A numerical generation baseline requires a specified reference planner or sampling pool. `iteration_delta` subtracts each iteration's own aggregates; restrict to shared tasks before claiming a paired improvement.

### Judged approach diversity

`approach_diversity_of_n` is **`K/N`**, where an evaluator jointly partitions the `N` proposed methods into `K` approaches. At `N=5`, one approach scores 0.2 and five score 1.0. GPT-5.6 Sol and Muse Wonder each used the v3 rubric on all 93 tasks (465 groups and 2,325 ideas). The plotted estimates use the GPT-5.6 Sol pass, rather than pooling both judges. Judged approaches, lexical distance over scored ideas, and reward spread measure different things. [Definition and coverage](APPROACH_DIVERSITY.md).

## 6. Task 1 metric definitions and ties

Ground truth is execution-derived **normalized reward**. In the reported `pairwise-structured` comparison, both A/B orientations per pair are aggregated into a Copeland permutation. Five selectors each cover all **465 matched groups**, using one canonical whole-group order with seed 0. The standalone selector supports the same configuration; a new run with multiple orders is a distinct comparison.

### Planner, selector, and scoring roles

- A **planner** produces the candidate methods. `planner_slot` identifies the source of the plans; it is the axis evaluated in Task 2 and the candidate-set axis in Task 1.
- A **Task 1 selector** ranks those same saved plans without seeing their outcome labels. `selector_slot` identifies the selector roster entry; `config` identifies the selection protocol (for example, `pairwise-structured`). Record actual model identity separately from both. In a selector × planner table, a same-model cell exists only when the actual model matches in both roles. It is not, by itself, evidence of self-preference.
- **Execution scores** come from task-specific verification code and the normalization and outcome rules above, not from a model judging the submission. The **approach-diversity judges** group proposed methods without seeing execution scores; their clusters do not supply Task 1 labels.

| Role in the reported experiments | Model or scoring code |
| --- | --- |
| Planners | GPT-5.6 Sol, Kimi K3, Muse Spark 1.2, Muse Spark 1.3, Muse Wonder |
| Auditor, executor, and reviewer | GPT-5.6 Sol, in three distinct roles with fixed prompts and decision rules |
| Task 1 selectors | GPT-5.6 Sol, Muse Spark 1.2, Muse Spark 1.3, Muse Wonder, Opus 5.5 |
| Approach-diversity judges | GPT-5.6 Sol and Muse Wonder, in separate v3 judging passes |
| Verifier | Task-specific grading code; the frozen research runs recorded Harbor shared mode |

Kimi K3 (`kimi_k3`) generated plans. The distinct Kimi-K3.1-Pro selector (`kimi_k31_pro`) has no result in the [reported comparison](TASK1_RESULTS.md). If included in a future comparison, that cell would be cross-model, not a same-model diagonal.

### Metrics

The random baseline picks one idea uniformly, or uniformly permutes all five for ranking metrics. Let `k` be the number of ideas tied for best, `best` the highest group reward, and `mean` the group's average reward.

| Metric | Definition | Range | Expected random baseline |
| --- | --- | --- | --- |
| Hit@1 | 1 if the pick is tied for best, otherwise 0 | `[0, 1]` | `k/5` |
| Picked normalized reward | Reward of the top-ranked idea | `[0, 1]` | `mean` |
| Regret | `best` minus the picked reward; lower is better | `[0, 1]` | `best − mean` |
| Kendall’s τ-b | Agreement between the predicted and reward rankings, accounting for ties | `[-1, 1]` | `0` |
| Spearman’s ρ | Correlation of predicted positions and reward ranks, using average ranks for ties | `[-1, 1]` | `0` |
| Pairwise agreement | Fraction of unequal-reward pairs ordered correctly | `[0, 1]` | `0.5` |

Use original score values on the truth side rather than flattening equal outcomes into a strict permutation. The selector's output is a permutation, so selector-side ties are not represented. All-tied groups and groups with fewer than two eligible candidates do not define rank correlation or pairwise agreement; top-1 does not define full-ranking metrics. Hit@1's random baseline is the number of maximally tied eligible plans divided by the eligible candidate count, not universally 1/5.

Hit@1 measures how often the selector finds a winner. Picked reward describes how well the chosen plan performs, while regret measures the gap to the best available option. Ranking metrics describe how well the selector orders the full set. Report per selector/configuration/planner/family and preserve task and candidate coverage. Do not pool across planners' different plan distributions. Pairwise mode compares both A/B orders; contradictory or malformed pairwise outputs split a tie in Copeland aggregation, with stable presentation-order tie-breaks. Provider failures are not valid model judgments. With multiple presentation orders, average order replicas within each task before task-level bootstrap. Stable task/order sorting makes seeded intervals independent of prediction row order.

## 7. Complete-task evaluation population

The [frozen bank](RUN_SCOPE.md) contains **93 tasks, 465 planner–task groups, and 2,325 generated plans**: five planners × five plans per task. The Task 1 and Task 2 reports use the same score labels. Each of the five Task 1 selectors ranked every group.

| Task family | Retained tasks | Planner–task groups | Generated plans | All-tied Task 1 groups |
| --- | ---: | ---: | ---: | ---: |
| AIRS-Bench | 17 | 85 | 425 | 4 |
| MLGym | 14 | 70 | 350 | 30 |
| MLE-bench | 62 | 310 | 1,550 | 90 |
| **Total** | **93** | **465** | **2,325** | **124** |

The 62 retained MLE-bench tasks span **21 Low, 32 Medium, and 9 High** upstream difficulty tiers; the benchmark excludes 13 other MLE-bench tasks as whole tasks. The separate [judged approach-diversity analysis](APPROACH_DIVERSITY.md) covers the same **93 tasks, 465 groups, and 2,325 ideas** per judge.

On a standalone final bundle, selection and scoring use the same **complete-task cohort (Group A)**: tasks where all five generated ideas from every represented planner have scores. The selector receives the full plans for each eligible group, without seeing scores or outcome statuses. A zero assigned for audit rejection, a reviewed-execution timeout, or a post-step crash counts as a score. Pre-step infrastructure failures, unfinished runs, or missing normalization do not provide a score for this set.

This complete-task intersection puts planner arms on the same problem population. Report partial-coverage tasks (group B) and zero-coverage tasks (group C) separately. Do not confuse these coverage groups with **MLE-bench Low/Medium/High complexity tiers**. Reports form Group A from the declared bundle: each retained task must contain all planner arms present in its family’s plan inventory and scores for all five generated ideas (IDs 0–4) from each arm. Reports disclose the source and included task counts, the excluded IDs, and source evidence counts. Frozen references bind the exact scored task set. Record exclusions, denominators, and known selection bias of the complete subset.

## 8. Verify the frozen evidence

Both benchmark-table replays use the same recorded labels. The scored bank distinguishes [measured rewards, status-assigned floors, and confirmed submission-fault floors](RUN_SCOPE.md#score-evidence). The download-based replay checks file checksums and Plan bindings and recomputes the tables from saved labels; it does not regrade submissions or derive normalization references.

See [reproduction](REPRODUCTION.md) for the sealed-reference contract and offline fixture. Build bundles from authoritative normalized outcomes, or from trusted raw verifier evidence and its matching task registry. Never infer unrecorded provenance.
