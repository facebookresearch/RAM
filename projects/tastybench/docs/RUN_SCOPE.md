# Benchmark scope and coverage

The bank contains **93 tasks and 2,325 generated plans**: five plans for each of five planners per task. The [retained task list](../assets/release_tasks.json) gives the included IDs. `scripts/plan_scope.json` lists the 13 excluded MLE-bench tasks. Exclusions apply to whole tasks and do not assign planner-fault zeros.

| Family | Retained tasks | Generated plans | Passed initial audit | Marked completed after passing | Timed out after passing | Other final outcomes after passing |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| AIRS-Bench | 17 | 425 | 386 | 302 (78.2%) | 36 | 48 |
| MLGym | 14 | 350 | 342 | 282 (82.5%) | 27 | 33 |
| MLE-bench | 62 | 1,550 | 1,337 | 902 (67.5%) | 230 | 205 |
| **Total** | **93** | **2,325** | **2,065** | **1,486 (72.0%)** | **293** | **286** |

MLE-bench retains 21 Low, 32 Medium, and 9 High tasks. Descriptive [plan analysis](PLAN_ANALYSIS.md) includes every generated plan on a retained task, including audit rejections. Passing the initial audit does not mean a plan completed. The 579 that passed but ended without completion received assigned zeros. A completed status does not imply a measured grade.

## Scored populations

- **Task 1:** Six selectors, including Opus 5.5 and Kimi-K3.1-Pro, each cover the same 465 planner–task groups in the [pairwise-structured comparison](TASK1_RESULTS.md).
- **Task 2 execution quality:** The [2,325 score labels](TASK2_RESULTS.md) cover all 465 groups: **1,474 measured rewards** and **851 assigned zeros**.
- **Approach diversity:** Each [v3 judge pass](APPROACH_DIVERSITY.md) covers the full bank: 93 tasks, 465 groups, and 2,325 ideas.

## Score evidence

Both tasks use the same final normalized scores. The **851 assigned zeros** comprise **260 audit exclusions**, **579 runs that ended without completion**, and **12 completed MLE-bench runs with confirmed submission faults** (nine invalid submissions and three missing submissions). The remaining **1,474** rows have measured rewards, including measurements that normalize to zero. The scored shards distinguish these cases with `reward_evidence`.

No unclassified grading-failure marker appears in the final scored cohort. All 93 tasks have five scored candidates per planner. A missing grade attributable to the verifier or harness is not a candidate score. The [offline replay](../README.md#reproduce-task-1-scores) uses the sealed score labels, not raw verifier or executor logs.
