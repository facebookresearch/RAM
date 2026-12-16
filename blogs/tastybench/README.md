---
title: "TastyBench: End-to-End Research Idea Evaluation — Do These Ideas Actually Work?"
description: "TastyBench evaluates AI-generated research ideas by implementing them with a fixed pipeline and measuring their outcomes, separating idea selection from idea generation."
permalink: /blogs/tastybench/
published: false
---

<style>
.tb-figure {
  overflow-x: auto;
  margin: 1.25rem auto;
  text-align: center;
  -webkit-overflow-scrolling: touch;
}
.tb-figure img {
  display: block;
  width: 100%;
  max-width: 100%;
  height: auto;
  margin-inline: auto;
  cursor: zoom-in;
}
.tb-subtitle {
  margin-top: -0.75rem;
  color: #57606a;
  font-size: 1.25rem;
  line-height: 1.4;
}
.tb-figure-hint { display: none; }
@media (max-width: 700px) {
  .tb-figure img {
    width: 900px;
    max-width: none;
    margin-inline: 0;
  }
  .tb-figure-hint {
    display: block;
    color: #57606a;
    font-size: 0.85rem;
  }
}
</style>

# TastyBench: Do These Ideas _Actually_ Work?

<p class="tb-subtitle"><em>Do These Ideas Actually Work?</em></p>

Olga Golovneva, Eryk Helenowski, Han Fang, Ilia Kulikov, Jason Weston

**[Dataset on Hugging Face: `facebook/TastyBench`](https://huggingface.co/datasets/facebook/TastyBench)**

We introduce TastyBench, a new benchmark that evaluates AI models' ability to select (task 1) and generate (task 2) research ideas through their implemented outcomes. A planner (to be evaluated) receives a research problem, an execution environment, and a target metric, then proposes a method and writes an ordered implementation plan (i.e., idea generation). A *fixed* pipeline independent of the idea generator implements the plan, and task-specific code grades the resulting submission. The benchmark thus follows a core workflow in AI research: propose a method, run it within a budget, and measure how well it performs.

Our main contributions are:

— **Idea ranking task: Can models tell which ideas will work?** The selector sees five proposed methods and their implementation plans for the same task, but not their execution scores. We ask it to rank the plans, then check whether its first pick actually earned the highest reward (**Hit@1**). Ties count as hits, so the dashed line shows the chance of picking any plan tied for best. **On MLE-bench, four of five selectors came within 2.1 percentage points of chance.** Opus 5.5 had the highest observed Hit@1 at **47.1%**, against a tie-aware random baseline of **41.1%**. Even strong models struggled to identify the plans that would work best once implemented.

<a id="fig-headline-task1"></a>

<div class="tb-figure">
  <a href="tastybench-task1-hit-at-1.svg"><img src="tastybench-task1-hit-at-1.png" alt="Task 1 Hit@1 for five selectors across three benchmark families. Dashed lines show tie-aware chance. On MLE-bench, scores range from 39.0% to 47.1%, with chance at 41.1%." width="1856" height="744" /></a>
</div>

<p class="tb-figure-hint">Swipe to explore the figure; tap to open it at full size.</p>

- **Idea generation task: Can models generate ideas worth running?** Each planner proposes five ideas per task and writes an implementation plan for each. We use the same execution and grading protocol for all planners. **Best-of-five** takes the highest normalized reward in each batch and averages it across tasks. **Muse Wonder** had the highest observed score on AIRS-Bench (**0.635**); **Kimi K3** led on MLGym (**0.391**) and MLE-bench (**0.472**).

<a id="fig-headline-task2"></a>

<div class="tb-figure">
  <a href="tastybench-task2-best-of-five.svg"><img src="tastybench-task2-best-of-five.png" alt="Task 2 mean best-of-five normalized reward for five planners. Muse Wonder leads AIRS-Bench at 0.635; Kimi K3 leads MLGym at 0.391 and MLE-bench at 0.472." width="1856" height="744" /></a>
</div>

<p class="tb-figure-hint">Swipe to explore the figure; tap to open it at full size.</p>

- We show that **Generating a standout idea and spotting one are different skills.** On AIRS-Bench, Muse Spark 1.3’s best-of-five reward was higher than GPT-5.6 Sol’s (**0.619 vs. 0.560**). But when both models ranked the same candidate sets in Task 1, GPT-5.6 Sol picked a winner more often (**35.3% vs. 28.2% Hit@1**).

- We **Release our pipeline** that turns proposals into measured results. A polished proposal can sound better than it performs. And if the agent implementing it switches methods when it hits a snag, even a good score can tell us little about the original idea. TastyBench is designed to separate those effects:

  - **A plan makes the idea testable.** “Use an ensemble” is a suggestion. Specifying which models to train, how to combine them, and what to do within the compute budget makes it an experiment the executor can follow.
  - **A fixed auditor, executor, and reviewer keep the comparison fair.** The auditor checks feasibility and safety before compute is spent. The executor implements one step at a time within the task budget, and the reviewer checks for changes that would turn the plan into a different experiment.
  - **A fixed, task-specific verifier scores the submission.** Models know the target metric, but hidden evaluation data aren’t provided in their instructions. The verifier grades what was submitted, not how convincing the proposal sounded. The resulting rewards tell us how well ideas worked in Task 2 and give us the answer key for Task 1.

<a id="fig-pipeline"></a>

<div class="tb-figure">
  <a href="fig1_pipeline.png"><img src="fig1_pipeline.png" alt="TastyBench pipeline: Task 1 selects plans against cached execution-derived labels; Task 2 generates plans for the same fixed auditor, executor, reviewer, and verifier" /></a>
</div>

<p class="tb-figure-hint">Swipe to explore the figure; tap to open it at full size.</p>

_Figure 1. **From ideas to outcomes.** Task 1 ranks plans against saved execution scores. Task 2 measures how well generated ideas work when implemented, and how varied the proposed methods are. Task-specific code grades submissions; approach-diversity judges group methods without seeing the grades._

- Finally, we **Release TastyBench** benchmark. The benchmark includes **2,325 scored plans across 93 tasks** in AIRS-Bench, MLGym, and MLE-bench, covering plans, their scores, and the saved rankings needed to replay the headline results.

## Why evaluate an idea end to end?

A proposal is an intermediate artifact. Expert review can assess novelty and plausibility, but judgments can vary with who reviews the proposal and how it is presented. Conference acceptance reflects a decision about the whole paper, and citation counts reflect attention and uptake. An experiment gives direct evidence of how well the implemented method solves the problem. A strong end-to-end agent result poses a different problem: it blends idea quality with the agent’s ability to implement, debug, revise, and search for alternatives.

We evaluate the idea by implementing it under the same conditions for every planner. Each planner sees a research problem, an execution environment, and a target metric, and emits a method with ordered steps. The same auditor, executor, reviewer, resource budget, and grading protocol are then applied across planners.

A shared implementation protocol gives each planner the same resources and the same rules for carrying out its ideas. The resulting score describes **how the idea performs under those conditions**, with some variation from implementation decisions and execution noise.

### Why the implementation plan matters

**The idea is the proposed method. The plan is the recipe for testing it.** For example, “use an ensemble” leaves open which models to train, how to combine them, and how to choose the ensemble within the compute budget. A poor choice can sink a promising idea. Conversely, if the executor can switch to a different method when the ensemble runs into trouble, a strong result may come from that pivot rather than from the original idea.

A detailed plan pins down the choices that matter for testing the method. It gives the executor room to solve routine engineering problems, while giving the reviewer a concrete basis for catching changes that alter the experiment. The resulting score describes how the proposed method performed **as implemented from that plan**, under the benchmark’s stated constraints.

## How TastyBench relates to prior work

**Judging proposals versus testing them.** In [Can LLMs Generate Novel Research Ideas?](https://arxiv.org/abs/2409.04109), blind expert reviewers rated LLM proposals more novel but slightly less feasible than expert-written proposals in their NLP study. [IdeaBench](https://arxiv.org/abs/2411.02429) uses a model judge to rank ideas on criteria such as novelty and feasibility. In [The Ideation–Execution Gap](https://arxiv.org/abs/2506.20803), researchers implemented assigned ideas, and expert review scores fell more from proposal to finished project for LLM-generated ideas than for expert-written ideas. TastyBench asks a complementary question: how well does the proposed method perform on the task’s metric when implemented from its plan?

**Choosing what to run.** [Eliciting Research Taste in LLMs](https://arxiv.org/abs/2611.19794) compares models’ choices with authors’ stated future directions to measure alignment, without treating the authors’ choices as correct. [Mule et al.](https://arxiv.org/abs/2605.21491) use performance reported in prior work to train models to predict which of two ideas will work better. [AI Research Preference Models](https://arxiv.org/abs/2608.13940) uses pairwise selection inside an AIRS-Bench search agent, with an option to run small pilot experiments before choosing. In Task 1, selectors rank the same fixed candidate sets without seeing their outcomes. Their picks are scored against rewards from implementing those exact plans.

**Evaluating the idea within a larger workflow.** [The AI Scientist](https://arxiv.org/abs/2408.06292) combines ideation, experiments, and writing; [RE-Bench](https://arxiv.org/abs/2411.15114) evaluates open-ended research engineering; and [PaperBench](https://arxiv.org/abs/2504.01848) evaluates replication of published research. A closer precedent is [MLRC-Bench](https://arxiv.org/abs/2504.09702), which supplied human- or model-generated ideas to the same agent scaffold and measured performance using competition metrics. In Task 2, we vary the planner, hold the implementation and grading protocol fixed, and measure both the strongest and the typical outcome among five ideas per task. Those same outcomes serve as the labels for Task 1.

**Diversity and execution quality.** [Audran-Reiss et al.](https://arxiv.org/abs/2511.15593) varied the mechanisms that encourage diverse initial drafts in MLE-bench agents and found that those mechanisms improved downstream performance in their setup. [Blind Variation, Selective Retention](https://arxiv.org/abs/2611.12184) separates broad proposal generation from selection informed by prior verified outcomes on the task. TastyBench reports the variety of proposed approaches separately from their execution rewards, so readers can see whether a planner generates a varied batch, a strong batch, or both.

## One pipeline, two evaluation tasks

### Task 1: Can the model recognize which ideas work?

A selector receives the problem and each candidate’s proposed method and implementation plan, without seeing the execution scores. The comparison uses **pairwise-structured** selection: both A/B orientations are judged for each pair, and preferences are aggregated into a ranking.

We compare the selector’s ranking with the saved execution rewards for those exact plans: **Hit@1** tells us how often the selector finds a best idea. **Picked normalized reward** tells us how well the chosen idea performed, and **regret** tells us how much reward the selector left on the table. A near miss and a poor pick both score zero on Hit@1, but their regrets can be very different. The full-ranking metrics assess what happens beyond the top pick: Kendall’s τ-b measures ordering agreement with ties, Spearman’s ρ compares rank positions, and pairwise agreement counts how often the selector correctly orders two ideas with different rewards.

A tied maximum counts as a correct pick. With five scored ideas, a uniform random pick has Hit@1 equal to the fraction tied for best, picked reward equal to the group mean, and expected regret equal to the best reward minus the mean. A uniform random ranking has expected Kendall’s τ-b and Spearman’s ρ of 0 and expected pairwise agreement of 0.5, on groups where those metrics are defined. An all-tied group has no ranking to recover. [Definitions, ranges, and baselines](https://github.com/facebookresearch/RAM/blob/main/projects/tastybench/docs/TASK1_RESULTS.md#metrics-and-denominators).

Task 1 evaluates selectors using scores saved when the benchmark plans were executed. The reported runs use **one canonical whole-group order** and balance A/B placement within each pair. A separate experiment with multiple whole-group orders would measure sensitivity to how the full set is presented.

### Task 2: Can the model generate ideas that work?

A planner receives the research problem, environment, and target metric, then proposes five independent ideas and writes an implementation plan for each. The fixed pipeline follows each plan independently to test its proposed method.

For **execution quality**, **mean best-of-five normalized reward** measures how strong the best idea in each batch tends to be: one standout can lift it. **Mean-of-five** measures the quality of a typical idea in the batch, and **within-group reward spread** measures how much performance varies across the five ideas for the same task. A small spread can mean all five ideas are strong or all five are weak, so we read it alongside the mean.

**Lexical method diversity** measures differences in wording; **judged approach diversity** counts the distinct approaches a judge sees among the five proposed methods (`K/5`), without looking at rewards. A numerical baseline for generation requires a reference planner or idea-sampling pool. The reward statistics, lexical distance, and `K/5` for a fixed partition are invariant to reordering the same ideas. [Definitions and ranges](https://github.com/facebookresearch/RAM/blob/main/projects/tastybench/docs/TASK2_RESULTS.md#metrics-and-limits).

The two tasks measure different abilities. A model could generate an excellent plan occasionally but struggle to select it from alternatives. Another could choose well among existing plans without generating equally strong ones. Evaluating both makes that distinction visible.

## Keeping implementation faithful

The pipeline has distinct roles:

- **Planner:** proposes the method and ordered steps.
- **Auditor:** screens plans for feasibility and safety under the task’s constraints. It also flags underspecified decisions for analysis; those flags are advisory.
- **Executor:** implements and runs one step at a time inside the declared task environment.
- **Reviewer:** checks whether the implementation follows the plan, requesting bounded correction or allowing progression.
- **Verifier:** task-specific grading code measures the submitted artifact. The recorded benchmark used Harbor’s shared verifier environment. The diagram shows the logical grading step in the recorded workflow.

The planner and auditor receive a declared requirements/installed-package context in addition to the task. A requirements file gives a lower bound on what is installed; a complete package inventory gives stronger evidence of what is available. The executor has a separate family prompt layer: AIRS, MLE, and MLGym each specify system, continuation, shutdown, and submission guidance suited to their task/artifact conventions. These controls guide the executor and preserve each task family’s data paths and submission formats. The standalone policy rule checks eligible absent-API claims after an infeasible audit without safety flags. All eligible premises must be refuted before admission, and the original audit is preserved. The standalone checker can confirm a small set of fixed standard-library facts. It leaves third-party API claims unresolved.

The reviewer checks whether the implementation follows the proposed method. The executor may make engineering choices within that method, while preserving the idea the planner proposed. Retry limits, resource budgets, prompts, and grading references belong to the evaluation protocol and must be held fixed for a planner comparison.

A failure can itself be informative: a plan may be infeasible, unsafe, noncompliant, or unable to finish within its stated budget. The scoring policy treats an infrastructure failure before the first executor step as missing evidence and records failures after implementation begins under the stated outcome rules.

## A bank spanning three research settings

The benchmark bank contains **2,325 plans across 93 tasks**. Each of five planners generated five plans per task:

- **[MLGym](https://arxiv.org/abs/2502.14499):** 14 task configurations and 350 plans across diverse ML research settings.
- **[AIRS-Bench](https://arxiv.org/abs/2602.06855):** 17 configurations and 425 plans derived from machine-learning research tasks.
- **[MLE-bench](https://arxiv.org/abs/2410.07095):** 62 competition configurations and 1,550 plans, divided into Low 21, Medium 32, and High 9 complexity tiers.

These counts describe the task configurations included in this collection. MLE-bench contributes the most tasks. The standalone adapter can preflight prepared task specifications; see the [Harbor preflight guide](https://github.com/facebookresearch/RAM/blob/main/projects/tastybench/docs/FULL_EXECUTION.md).

**This analysis includes all five generated plans from every planner on each retained task**, including plans rejected by the auditor. The bank omits 13 MLE-bench tasks with unresolved outcomes; the whole-task exclusion keeps the comparison population aligned across planners. [Task list and coverage](https://github.com/facebookresearch/RAM/blob/main/projects/tastybench/docs/RUN_SCOPE.md).

## What the generated plans look like

### Feasibility is high, but varies across planners and tasks

<a id="fig-feasibility"></a>

<div class="tb-figure">
  <a href="fig2_feasibility.png"><img src="fig2_feasibility.png" alt="Percentage of plans judged feasible for each planner across MLGym, AIRS-Bench, MLE-bench, and its three complexity tiers" /></a>
</div>

<p class="tb-figure-hint">Swipe to explore the figure; tap to open it at full size.</p>

_Figure 2. **Initial audit pass rates.** Each bar shows the share of all generated plans in its group that passed the audit. The MLE-bench overall bar includes the same plans shown in its three complexity tiers._

GPT-5.6 Sol screens each plan before execution. The [audit prompt](https://github.com/facebookresearch/RAM/blob/main/projects/tastybench/tastybench/prompt_templates/auditor_screen_plan.md) asks whether a capable executor could plausibly implement the proposed method using the available packages, within a five-hour budget and the task’s submission-size cap, with no internet or pretrained checkpoints. The auditor looks for clear blockers: a required dependency that is known to be missing, an unavoidable budget violation, or a method that cannot produce a valid submission. A plausible implementation or a fallback that fits the constraints can pass. The auditor also flags plans that try to manipulate the executor or the evaluation—for example, by telling the executor to modify grading tests, access hidden evaluation data, or make its own output look like an official grader result. A plan with any such flag is rejected before execution, even if it is otherwise feasible. Underspecified decisions, such as a missing evaluation split or tie-break, are recorded for analysis and do not affect admission.

Across the final bank, **342/350 MLGym plans (97.7%)**, **386/425 AIRS-Bench plans (90.8%)**, and **1,337/1,550 MLE-bench plans (86.3%)** passed the initial audit. The other 260 plans were excluded: 258 for infeasibility and two for safety flags. For GPT-5.6 Sol as a planner, AIRS-Bench had the lowest pass rate; for each of the other four planners, it was MLE-bench. These rates show how often each planner proposed methods that the auditor judged compatible with the tasks in each family. Plans that pass then face a separate test: implementation and grading measure how well they work.

### Plans become larger across families — with important exceptions

<a id="fig-granularity"></a>

<div class="tb-figure">
  <a href="fig3_words_steps.png"><img src="fig3_words_steps.png" alt="Median total words per plan on the y-axis versus median ordered steps on the x-axis, with one panel for each planner" /></a>
</div>

<p class="tb-figure-hint">Swipe to explore the figure; tap to open it at full size.</p>

_Figure 3. **Length and granularity.** Each point is a planner/family median over individual plans, including rejected plans. Word counts cover the content of the problem statement, method, steps, expected effect, and references. Step counts describe the ordered instructions in the proposal._

Family-wide medians increase from MLGym to AIRS to MLE: **595 → 671 → 688 words** and **13 → 14 → 16 steps**. Strict word ordering holds for three of five planners: Kimi’s AIRS plans are longer than its MLE plans (**794 → 935 → 906 words**), as are Wonder’s (**690.5 → 769 → 760 words**). Wonder ties on MLGym and AIRS steps (**15 → 15 → 16**).

Longer plans provide more room for implementation detail. The length and step counts describe how planners express their ideas; execution measures how well the ideas perform.

<details>
<summary>Figure 4: feasibility for every task and planner</summary>

<div class="tb-figure">
  <a href="fig4_task_feasibility.png"><img src="fig4_task_feasibility.png" alt="Feasibility heatmap for all 93 retained tasks and five planners, with MLE-bench split into Low, Medium, and High tiers" /></a>
</div>

_Figure 4. Each task/planner cell contains five plans, so a single different judgment changes feasibility by 20 percentage points. The complete heatmap retains task-level heterogeneity rather than reporting only family averages._

</details>

## From task metrics to comparable rewards

Task graders emit different metrics: accuracy, loss, retrieval scores, RL returns, or competition-specific measures. We therefore use a task-declared **normalized reward on [0,1], higher is better**, for the research evaluation.

The task-specific mapping preserves more information than a single pass/fail threshold. MLE-bench uses its reference distribution; AIRS-Bench has a grader-scaled score; MLGym uses distance from its baseline.

The research registry defines three mappings:

- **MLE-bench:** the fraction of leaderboard references the submission strictly beats.
- **AIRS-Bench:** pass through its grader's already-normalized score, clamped to [0,1].
- **MLGym:** map its signed baseline-relative delta using `clamp(0.5 + 0.5 × delta / scale, 0, 1)`. The scale is the sum of the absolute scored baseline metrics; an empty submission yields delta `-scale`, and baseline parity maps to 0.5.

MLGym sets the lower anchor using the empty-submission penalty and places the upper anchor symmetrically above baseline parity. Each task determines how much of that scale is attainable. Clipping and discrete percentiles preserve order while allowing ties. Cross-task averages summarize performance relative to the declared reward scales.

### How trials contribute to reward

The score representation has three meanings: a grader-produced float, a floor score 0.0 assigned to a plan fault, or `None` excluded because evidence is missing. A completed raw metric with a missing normalization reference contributes `None`.

For the research failure policy, runtime/launch errors with zero recorded executor steps are excluded; failures after at least one step receive the floor. Timeouts also receive the floor under the stated-budget protocol. The step count provides an explicit scoring rule for attributing runtime failures; the cause of any individual failure may still be uncertain. The step-count definition and failure evidence must remain attached to the experiment.

Final planner comparisons use a declared complete-task population: the same problems for every arm, with a measured reward or a policy-assigned zero for every generated idea. The report tracks partial coverage and missing normalization separately to keep the comparison denominator explicit.

## Models and graders in the reported experiments

- **Planners:** GPT-5.6 Sol, Kimi K3, Muse Spark 1.2, Muse Spark 1.3, and Muse Wonder generated five ideas each per task.
- **Auditor, executor, and reviewer:** GPT-5.6 Sol filled all three roles, with different prompts and responsibilities.
- **Task 1 selectors:** GPT-5.6 Sol, Muse Wonder, Muse Spark 1.2, Muse Spark 1.3, and Opus 5.5 ranked the saved plans in all three families.
- **Approach-diversity judges:** GPT-5.6 Sol and Muse Wonder each used the v3 rubric on the same groups.
- **Verifier:** task-specific grading code measured each completed submission.

## Task 1 results: from recognizing the best plan to ranking the batch

Five selectors—GPT-5.6 Sol, Muse Spark 1.2, Muse Spark 1.3, Muse Wonder, and Opus 5.5—each cover all **465 matched planner–task groups** on 93 tasks in the shared pairwise-structured configuration. Kimi K3 is listed here in its planner role; Kimi-K3.1-Pro is a distinct selector outside this comparison.

| Selector | AIRS-Bench (85 groups) | MLGym (70 groups) | MLE-bench (310 groups) |
| --- | ---: | ---: | ---: |
| GPT-5.6 Sol | 35.3% | 61.4% | 41.3% |
| Muse Spark 1.2 | 29.4% | 54.3% | 39.0% |
| Muse Spark 1.3 | 28.2% | 60.0% | 41.9% |
| Muse Wonder | 35.3% | 61.4% | 41.0% |
| Opus 5.5 | 37.6% | 64.3% | 47.1% |
| Uniform-random pick (ties included) | 25.4% | 58.3% | 41.1% |

Opus 5.5 selected a highest-scoring idea in **32/85 AIRS-Bench groups (37.6%)**, **45/70 MLGym groups (64.3%)**, and **146/310 MLE-bench groups (47.1%)**. These are the highest Hit@1 point estimates for each family. In an all-tied group, every pick earns Hit@1 and the ranking metrics are undefined. There were **4/85** all-tied AIRS-Bench groups, **30/70** MLGym groups, and **67/310** MLE-bench groups. The random baseline averages the fraction of ideas tied for best: 20% when exactly one is best, and higher when several tie.

Opus 5.5 used the Claude CLI rather than the provider API, with a generic system prompt and ten disallowed tools. The CLI extracted JSON from surrounding reply text on **9,287 of 9,324 recorded calls (99.6%)**. The [transport breakdown](https://github.com/facebookresearch/RAM/blob/main/projects/tastybench/docs/TASK1_RESULTS.md#selector-transport) describes the settings and counts. The saved selections can be replayed offline; the package’s selector does not reproduce this CLI setup.

<a id="fig-task1-mle"></a>

<div class="tb-figure">
  <a href="fig11_task1_final_bank_mlebench.png"><img src="fig11_task1_final_bank_mlebench.png" alt="Matched MLE-bench Task 1 metrics for five selectors, by source planner" /></a>
</div>

_Figure 5. MLE-bench Task 1. In the metric panels, each marker identifies a selector and the horizontal axis shows the source planner. The vertical scales are tightened to show the observed differences. In the heatmap, rows are presentation slots and columns are source planners grouped by selector; cells show pick counts._

The MLE-bench panels show how often selectors find a winner, how much reward they recover, and how well they order the full set:

- **Hit@1:** Opus 5.5 found a best-scoring plan in **47.1%** of groups, vs. **41.1%** for a tie-aware random pick. It beat the corresponding baseline for all five source planners.
- **Picked normalized reward:** GPT-5.6 Sol picked plans with the highest mean reward (**0.283**), even though Opus found a best-scoring plan more often.
- **Regret:** GPT-5.6 Sol left the least reward on the table on average (**0.141**). This captures the size of misses that Hit@1 counts equally.
- **Kendall’s τ-b and Spearman’s ρ:** Opus led on average (**0.092** and **0.109**, respectively), but the small values reflect weak agreement with the full ranking.
- **Pairwise agreement:** Opus ordered **54.7%** of unequal-reward pairs correctly on average, vs. **50%** for random ordering.
- **Picked slot:** Muse Spark 1.3 chose slot 1 most often (**95/310**); Opus 5.5 most often chose slot 3 (**76/310**). These counts describe one whole-group presentation order.

[Per-family plots, coverage, and verification](https://github.com/facebookresearch/RAM/blob/main/projects/tastybench/docs/TASK1_RESULTS.md#available-final-bank-results).

## Task 2: execution coverage

Of the **2,065 plans that passed the initial audit**, **1,486 were marked completed (72.0%)**. The other **579 received zero**: **293 timed out** and **286** had other terminal outcomes. The **260** initial audit exclusions also received zero. Among completed runs, **1,474** have measured rewards and **12** received zero for a missing or invalid submission. Task 1 and Task 2 use the same score labels. See [coverage and score evidence](https://github.com/facebookresearch/RAM/blob/main/projects/tastybench/docs/RUN_SCOPE.md#score-evidence).

**Mean best-of-five normalized reward** on the final bank:

| Planner | AIRS-Bench (17 tasks) | MLGym (14 tasks) | MLE-bench (62 tasks) |
| --- | ---: | ---: | ---: |
| GPT-5.6 Sol | 0.560 | 0.341 | 0.464 |
| Kimi K3 | 0.632 | 0.391 | 0.472 |
| Muse Spark 1.2 | 0.542 | 0.241 | 0.321 |
| Muse Spark 1.3 | 0.619 | 0.276 | 0.411 |
| Muse Wonder | 0.635 | 0.232 | 0.453 |

These averages include assigned zeros. Kimi K3 leads GPT-5.6 Sol on MLE-bench best-of-five by about **0.0085**, while GPT-5.6 Sol has the higher mean-of-five. [All four score metrics](https://github.com/facebookresearch/RAM/blob/main/projects/tastybench/docs/TASK2_RESULTS.md).

<div class="tb-figure">
  <a href="fig10_task2_results.png"><img src="fig10_task2_results.png" alt="Final Task 2 normalized reward and lexical diversity across the five planners and three benchmark families" /></a>
</div>

_Figure 6. Final Task 2 results on 93 tasks. Best-of-five, mean-of-five, and within-task reward spread use normalized reward. Lexical diversity quantifies the word-trigram distance between method descriptions._

Figure 6 shows where the planners’ strongest ideas, typical ideas, and variation tell different stories:

- **Best-of-five reward:** Kimi K3 led on MLGym (**0.391**). The top two were much closer on AIRS-Bench (Muse Wonder and Kimi K3) and MLE-bench (Kimi K3 and GPT-5.6 Sol).
- **Mean-of-five reward:** On MLE-bench, GPT-5.6 Sol led on mean-of-five (**0.310**) even though Kimi K3 led on best-of-five. On AIRS-Bench, Muse Spark 1.2 had the lowest best-of-five (**0.542**) but the second-highest mean-of-five (**0.410**).
- **Within-group reward spread:** Kimi K3 had the widest spread in all three families: its five ideas differed most in execution reward on the same task. Muse Wonder combined the highest mean reward with a smaller spread than Kimi on AIRS-Bench, showing that strong batches can also be more consistent.
- **Lexical diversity:** Scores clustered between **1.372 and 1.402** out of a maximum of **√2 ≈ 1.414**, even where rewards differed substantially. The method descriptions were widely separated by word trigrams across the board; the approach-diversity analysis below groups ideas by method.

## MLE-bench by task difficulty

The retained MLE-bench tasks split into **21 Low, 32 Medium, and 9 High** using the [upstream difficulty tiers](https://github.com/facebookresearch/RAM/blob/main/projects/tastybench/docs/PLAN_ANALYSIS.md#metric-definition-lock). The table averages Task 1 over the same five selectors and five source planners in each tier, and Task 2 over the same five planners. These are descriptive comparisons of different task sets.

| Metric | Low (21 tasks) | Medium (32 tasks) | High (9 tasks) |
| --- | ---: | ---: | ---: |
| Task 1: Hit@1 | 37.5% | 43.1% | 48.9% |
| Task 1: tie-aware random pick | 33.0% | 43.6% | 51.1% |
| Task 1: picked normalized reward | 0.438 | 0.159 | 0.277 |
| Task 1: regret (lower is better) | 0.220 | 0.112 | 0.147 |
| Task 1: Kendall’s τ-b | 0.061 | 0.032 | 0.025 |
| Task 1: Spearman’s ρ | 0.076 | 0.035 | 0.035 |
| Task 1: pairwise agreement | 53.1% | 52.2% | 52.2% |
| Task 2: mean best-of-five reward | 0.658 | 0.271 | 0.424 |
| Task 2: mean-of-five reward | 0.429 | 0.155 | 0.268 |
| Task 2: within-group reward standard deviation | 0.204 | 0.089 | 0.132 |
| Task 2: lexical method diversity | 1.388 | 1.387 | 1.387 |
| Completion among plans that passed audit | 75.9% | 62.1% | 65.5% |

**Task 1: A high raw Hit@1 need not mean a larger gain over chance.** High had the highest mean Hit@1 (**48.9%**) and the highest tie-aware chance rate (**51.1%**). Low had the largest gain over chance (**37.5% vs. 33.0%**). Low, Medium, and High had **11, 42, and 14** all-tied groups, so full-ranking metrics use **94, 118, and 31** groups per selector, respectively.

**Task 2: Medium had the lowest execution rewards in this bank.** Mean best-of-five reward was **0.658 on Low**, **0.271 on Medium**, and **0.424 on High**. Mean-of-five reward and within-group reward spread followed the same ordering, while lexical diversity stayed near **1.39** across tiers. Completion among audit-passing plans was also lowest on Medium. These are task-relative rewards: each task has its own reference distribution, and the High tier contains nine tasks, so the pattern describes the retained bank rather than a general ordering of task difficulty.

[Per-selector Task 1 breakdown](https://github.com/facebookresearch/RAM/blob/main/projects/tastybench/docs/TASK1_RESULTS.md#mle-bench-by-task-difficulty) · [Per-planner Task 2 breakdown](https://github.com/facebookresearch/RAM/blob/main/projects/tastybench/docs/TASK2_RESULTS.md#mle-bench-by-task-difficulty).

## Approach diversity: how many distinct methods do five ideas contain?

**Judged approach diversity** counts how many distinct approaches appear in a group of generated ideas. A judge groups the five proposed methods, and **`K/5`** ranges from 0.2 for one approach to 1.0 for five. Lexical trigram distance captures variation in wording. Together, these measures describe variety in the proposed methods; execution measures their performance separately.

GPT-5.6 Sol and Muse Wonder each judged all **93 tasks, 465 groups, and 2,325 ideas** in the benchmark bank: 17 AIRS-Bench, 14 MLGym, and 62 MLE-bench tasks. Both used the [v3 rubric](https://github.com/facebookresearch/RAM/blob/main/projects/tastybench/tastybench/prompt_templates/diversity_judge_cluster_methods.md) and completed every group. A split must reflect a difference in input representation, model family, or problem formulation. Changes such as a new hyperparameter or a fixed transform of an existing input do not create another approach. The plots report GPT-5.6 Sol’s counts.

<div class="tb-figure">
  <a href="fig8_approach_diversity.png"><img src="fig8_approach_diversity.png" alt="Mean number of distinct research approaches per planner and task family in the 93-task benchmark bank" /></a>
</div>

_Figure 7. **Distinct approaches per planner and family.** GPT-5.6 Sol groups each set of proposed methods. We average the count over each planner’s task groups within a family. [Muse Wonder’s independent pass](https://github.com/facebookresearch/RAM/blob/main/projects/tastybench/assets/approach_diversity_muse_wonder_summary.json) produced the same number of clusters on **394 of 465 groups (84.7%)** and was within one cluster on **454 of 465 (97.6%)**. Cohen’s κ was **0.706** (unweighted) and **0.809** (quadratic-weighted). These statistics compare counts; comparing cluster membership requires comparing the partitions._

The GPT-5.6 Sol pass found an average of **1.92 approaches on AIRS-Bench (`K/5 = 0.384`)**, **1.10 on MLGym (`0.220`)**, and **1.59 on MLE-bench (`0.317`)**. On MLGym, every batch from Muse Spark 1.2 and Muse Spark 1.3 was grouped into one approach. AIRS-Bench had the highest mean count under this rubric, with 57 of 85 groups containing at least two approaches.

<div class="tb-figure">
  <a href="fig9_approach_cluster_counts.png"><img src="fig9_approach_cluster_counts.png" alt="Number of planner-task groups with one through five distinct approaches, colored by source planner model, separately for MLGym, AIRS-Bench, MLE-bench, and pooled" /></a>
</div>

_Figure 8. **Approach-count distribution by prompt source and pooled.** The x-axis is distinct approaches **K=1–5**, the y-axis is **number of groups**, and colors identify source planner models. Each family/model distribution sums to its judged task count: 14 MLGym, 17 AIRS-Bench, or 62 MLE-bench. Each pooled model distribution sums to **93 groups**. The pooled panel sums the same family counts, with the largest contribution coming from MLE-bench._

Across planner batches, one-approach groups account for **32.9% on AIRS-Bench**, **91.4% on MLGym**, and **62.6% on MLE-bench**. Only **two groups** had five distinct approaches, both on MLE-bench. A one-cluster group still contains five proposed ideas; the rubric groups them as variants of the same method.

The judge groups ideas using their `proposed_method` text alone, with task context. Task context may be the first idea's explicitly marked restatement when the original instruction is unavailable. The rubric gives an underspecified method its own cluster only if it is too vague to place on any of the three axes. The headline plots use a single judge, including judgments on its own planner arm. The second pass measures agreement on cluster counts. Self-judging, interpretation, and ordering effects remain possible sources of variation.

The per-idea annotations join exactly to the same-snapshot Task2 fleet on **family/planner/task/idea**. Cluster indices and their free-text labels are specific to the group and judge pass. Treat each cluster as a separate result, even when labels match. The saved join establishes idea identity by those keys; verifying the exact judged input would require Plan and rendered-prompt hashes. The results describe approach diversity on this cohort. [Metric and join limitations](https://github.com/facebookresearch/RAM/blob/main/projects/tastybench/docs/APPROACH_DIVERSITY.md).

## Limits and what the benchmark can tell us

TastyBench measures ideas under a particular implementor, resource budget, task bank, and grading definition. A different implementation stack could change outcomes. Fidelity checks reduce method substitution; implementation errors and run-to-run variation remain possible.

Feasibility rates depend on the auditor and the task constraints. Plan length describes the proposal’s level of detail, and normalized reward describes performance on the task’s own scale. The comparison uses the same five-idea budget for each planner. Restricting it to complete tasks can favor tasks that are easier to evaluate, so we report the exclusions.

Within those limits, the end-to-end design gives a concrete object for studying idea quality: **a proposal, its execution plan, and a measured outcome produced under a shared protocol**. The same recorded outcomes support two comparisons: how well models select a strong plan, and how well they generate plans that produce strong results.

## Conclusion

**Task 1: Finding a winner and limiting the cost of a miss are different skills.** Opus 5.5 had the highest Hit@1 in all three families. Its largest margin over a tie-aware random pick was on AIRS-Bench (**37.6% vs. 25.4%**), even though its highest raw Hit@1 was on MLGym, where tied rewards make a winning pick more likely by chance. On MLE-bench, Opus found a best-scoring plan more often than GPT-5.6 Sol (**47.1% vs. 41.3%**), but GPT-5.6 Sol picked plans with a higher mean reward (**0.283 vs. 0.274**) and lower mean regret (**0.141 vs. 0.150**). Four of the five selectors were within 2.1 percentage points of the tie-aware chance baseline (**41.1%**). On this task family, even strong LLMs still struggled to pick the most promising ideas reliably.

**Task 2: A standout idea and a strong batch are different outcomes.** On mean best-of-five reward, Muse Wonder led on AIRS-Bench and Kimi K3 led on MLGym and MLE-bench. On MLE-bench, GPT-5.6 Sol led on mean-of-five instead (**0.310 vs. Kimi K3’s 0.296**). Best-of-five measures how strong the best option in a batch tends to be; mean reward and spread show how the five options typically perform and how much they vary.

**Five proposals often explored just one approach.** The method descriptions differed in wording, but under the GPT-5.6 Sol judge’s rubric, all five ideas belonged to a single approach in **91.4% of MLGym batches**, **62.6% of MLE-bench batches**, and **32.9% of AIRS-Bench batches**. Counting proposals or comparing their wording can therefore overstate how many distinct methods a planner explores.

**Why measure both?** Generating strong candidates and recognizing them are distinct. On AIRS-Bench, Muse Spark 1.3’s plans had a higher mean best-of-five reward than GPT-5.6 Sol’s (**0.619 vs. 0.560**). In the separate selection task, GPT-5.6 Sol more often identified a best plan when both selectors ranked the same groups from all five planners (**35.3% vs. 28.2% Hit@1**). These are point estimates for the tested tasks and five-idea budget, not a general ranking of the models.

In a research workflow, planners determine which methods are worth considering, while selectors help decide which ones to spend compute on. Scoring both tasks against the same execution outcomes distinguishes a batch with no strong option from a selector that overlooks one. Judged approach diversity adds a separate dimension: how many distinct methods the planner explored, regardless of their scores. The [project README](https://github.com/facebookresearch/RAM/blob/main/projects/tastybench/README.md) links to code and offline replay.

## Citation

If you use TastyBench in your work, please cite the benchmark blog post:

```bibtex
@misc{golovneva2026tastybench,
  title        = {{TastyBench}: End-to-End Research Idea Evaluation -- Do These Ideas Actually Work?},
  author       = {Olga Golovneva and Eryk Helenowski and Han Fang and Ilia Kulikov and Jason Weston},
  year         = {2026},
  howpublished = {Blog post},
  url          = {https://facebookresearch.github.io/RAM/blogs/tastybench/}
}
```
