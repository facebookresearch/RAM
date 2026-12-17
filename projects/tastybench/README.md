# TastyBench: End-to-End Research Idea Evaluation --  *Do These Research Ideas Actually Work?*

Olga Golovneva, Eryk Helenowski, Han Fang, Ilia Kulikov, Jason Weston

We introduce TastyBench, a new benchmark that evaluates AI models' ability to **select** (task 1) and **generate** (task 2) research ideas through their implemented outcomes. A planner receives a research problem, an execution environment, and a target metric, then proposes a method and writes an ordered implementation plan. A *fixed* pipeline independent of the idea generator implements the plan, and task-specific code grades the resulting submission. The benchmark thus follows a core workflow in AI research: propose a method, run it within a budget, and measure how well it performs. TastyBench evaluates through measured performance rather than using expert ratings, conference acceptance, or citation counts as proxies for whether the idea works, as in other proposed approaches.

This standalone package provides offline evaluation, public-provider planning/auditing/selection, and prepared-task preflight for public Harbor. The [blog](blog_post/README.md) explains the motivation, methods, and findings. This README covers the benchmark, runnable workflows, and results.

## Benchmark overview

**A research idea proposes a method; an implementation plan specifies how to test it.** The plan spells out the steps and consequential choices, such as how to prepare data, train the model, and select a configuration within the budget. Even a promising idea can fail if those choices go wrong. If the plan leaves them open, the implementer can inadvertently undermine the idea or pivot to a different method whose success would be credited to the original proposal. A detailed plan gives the executor a concrete recipe and the reviewer a basis for checking that the experiment tests the proposed method.

[![TastyBench: Task 1 selects plans against cached execution outcomes; Task 2 generates plans for fixed execution and grading](assets/tastybench-t1-t2-pipeline.png)](assets/tastybench-t1-t2-pipeline.svg)

*Task 1 scores picks and rankings against cached outcomes. Task 2 measures idea-set breadth with judged approach diversity and execution quality with normalized reward.*

### Task 1 — Idea selection and ranking

The selector sees the task instructions and each candidate’s proposed method and implementation plan, but not its execution score. Pairwise-structured selection compares both orientations of each pair. All five generated ideas in each reported group have scores. The random baseline picks one uniformly or, for ranking metrics, uniformly permutes all five. Let `k` be the number tied for best, `best` the highest reward, and `mean` the average reward in the group.

- **Hit@1** — `1` if the pick is tied for best, otherwise `0`. Range: `[0, 1]`. Random baseline: `k/5` (20% if one idea is best).
- **Picked normalized reward** — the execution reward of the top-ranked idea. Range: `[0, 1]`. Random baseline: `mean`.
- **Regret** — `best` minus the picked reward. Range: `[0, 1]`; lower is better. Random baseline: `best − mean`.
- **Kendall’s τ-b** — agreement between the predicted and reward rankings, accounting for ties. Range: `[-1, 1]`. Random baseline: `0`.
- **Spearman’s ρ** — correlation between predicted positions and reward ranks, using average ranks for ties. Range: `[-1, 1]`. Random baseline: `0`.
- **Pairwise agreement** — fraction of unequal-reward pairs ordered correctly. Range: `[0, 1]`. Random baseline: `0.5`.

**Hit@1** tells us how often the selector finds a best idea, counting ties. **Picked reward** tells us how good the choice was in absolute terms, and **regret** tells us how much reward it left on the table. A near miss and a poor pick both score zero on Hit@1, but their regrets can be very different. **Kendall’s τ-b**, **Spearman’s ρ**, and **pairwise agreement** assess the full ordering: agreement with ties, agreement in rank positions, and the fraction of unequal-reward pairs ordered correctly, respectively.

### Task 2 — Idea generation

Each planner generates five ideas per task and writes an implementation plan for each. The execution metrics use normalized rewards, including assigned failure-floor zeros. The first four metrics are calculated per task and averaged across the eligible tasks for each planner and family. Unlike selection, **generation has no built-in random baseline**: randomly reordering the same ideas changes none of these metrics. A numerical baseline would require a specified reference planner or sampling pool.

- **Mean best-of-five reward** — take the highest reward among a planner’s five plans on each task, then average across tasks. Range: `[0, 1]`.
- **Mean-of-five reward** — average the five rewards on each task. Range: `[0, 1]`.
- **Within-group reward standard deviation** — population standard deviation of the five rewards on each task. Range: `[0, √6/5]` (approximately `[0, 0.490]` for five scores in `[0, 1]`).
- **Lexical method diversity** — mean pairwise Euclidean distance between L2-normalized word-trigram vectors of the proposed methods. Range: `[0, √2]`.
- **Judged approach diversity** — `K/N`, the number of distinct approaches divided by the number of ideas judged. Range: `[0.2, 1]` when all five are judged.

**Mean best-of-five** tells us how strong the best idea in a batch tends to be: one standout can lift it. **Mean-of-five** tells us how good a typical idea is, and **within-group reward spread** tells us how consistent the five ideas are on the same task. A small spread can mean the ideas are uniformly strong or uniformly weak, so it is most informative alongside the mean.

### Pipeline roles

1. **Planner:** proposes the method and ordered execution steps; this is the model being evaluated for Task 2.
2. **Auditor:** reviews feasibility, safety, and specification completeness.
3. **Executor:** implements and runs one plan step at a time under the declared resources/budget.
4. **Reviewer:** checks fidelity to the original plan, with bounded corrections or advancement to the next step.
5. **Verifier:** task-specific code grades the resulting submission. The recorded runs used Harbor’s shared verifier.

Within each task, the evaluation is designed to compare planners under a common protocol: the same auditor, executor, and reviewer models, with fixed decision rules, resource limits, and grading criteria. The comparison measures idea quality under that protocol; it still reflects implementation errors and execution variability.

The [prompt inventory](docs/PROMPTS.md) contains six role templates, API-check and approach-diversity prompts, and three family overlays. Some prompts assume particular resources and submission formats; mismatched tasks need an explicitly reviewed override.

### Task families

The benchmark bank contains **93 tasks × five planners × five plans = 2,325 plans**:

| Family | Task configurations | Generated plans | Scope |
| --- | ---: | ---: | --- |
| AIRS-Bench | 17 | 425 | Research tasks derived from machine-learning papers |
| MLGym | 14 | 350 | Diverse ML research/task configurations |
| MLE-bench | 62 | 1,550 | Kaggle-derived competitions split by difficulty: Low 21, Medium 32, High 9 |

All generated plans on retained tasks remain in the descriptive analysis, including rejected plans. See the [retained task list](assets/release_tasks.json) and [coverage notes](docs/RUN_SCOPE.md). There is no per-plan feasibility or execution-success filter. See [task preparation](docs/TASK_ADAPTERS.md) and [plan-analysis definitions](docs/PLAN_ANALYSIS.md).

## How to run the code

### Install and try both scoring tasks without model calls

From a clone of RAM, run `cd projects/tastybench`. The checkout includes a **fixture generator**: the first Python command below creates the synthetic scoring bundle at `$work/fixture/dataset`, along with its predictions and reference. The next commands use those exact files. **This is an installation and scoring smoke test on invented data. It generates no research ideas, calls no models, and does not evaluate the real benchmark.**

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

### Download the latest plans

From `projects/tastybench`, install the Hugging Face extra and download [facebook/TastyBench](https://huggingface.co/datasets/facebook/TastyBench) using an account with dataset access:

```bash
uv sync --frozen --extra dev --extra hf
uv run --no-sync hf download facebook/TastyBench \
  --repo-type dataset --local-dir /tmp/new-tastybench-data
```

Without `--revision`, this downloads from the default branch. For the tables below, add `--revision 6fb9adcc976c3566e65396d776cfd1911eeebc10`. Use a new download directory when switching revisions. The scored export stores `normalized_reward` and its evidence category in each plan row. The two replay commands below require the scored shards, `replay.jsonl`, and `replay_manifest.json`. The pinned release includes Kimi-K3.1-Pro’s rankings in the checksummed `replay_task1_kimi_k31_pro.jsonl` file; earlier revisions replay only the original five selectors. A plans-only revision can be inspected but cannot be replayed. A fresh checkout does not include these data files.

Use `hf download` for this scored release. The separate `tastybench download` command requires an explicit repository that contains a strict scoring bundle (`dataset.json`).

### Reproduce Task 1 scores

Use the download directory directly. Add `--table` to print the headline and MLE-bench difficulty tables. Use `--table` alone for terminal output, or combine it with `--output` to also save the full JSON report. The full report includes Hit@1, tie-aware chance, picked reward, regret, Kendall’s τ-b, Spearman’s ρ, pairwise agreement, coverage, and pick-slot counts. It compares saved single-order rankings with the five scores per group, without calling the selectors again.

```bash
uv run --no-sync python -m scripts.replay_scored_release /tmp/new-tastybench-data \
  --task 1 --table --output /tmp/tastybench-task1-replay.json
```

### Reproduce Task 2 scores

From the same download, recompute mean best-of-five, mean-of-five, reward spread, lexical diversity, and execution coverage. The saved v3 counts also give judged approach diversity, its distribution, and agreement between the judges. The report includes MLE-bench difficulty breakdowns. This replays the [score labels used in the blog](docs/RUN_SCOPE.md#score-evidence), with assigned zeros distinguished from measured rewards. The replay does not execute plans or verify an independent scoring-bundle reference.

```bash
uv run --no-sync python -m scripts.replay_scored_release /tmp/new-tastybench-data \
  --task 2 --table --output /tmp/tastybench-task2-replay.json
```

### Task 1: Rank ideas with your planner model

In Task 1 your model acts as the **selector**. Provide a bundle containing the original problems and the candidate plans you want it to compare. [Build a bundle](docs/REPRODUCTION.md#score-and-replay-a-local-bundle) from matching problem and plan records; for selection without grades, omit `--outcomes` and use `--label-state pending`. The scored-plan shards do not include the original task instructions. The command writes `predictions.jsonl` to a new directory. To score your predictions, provide a matching bundle with valid outcomes.

```bash
uv run --no-sync tastybench select /path/to/candidate-bundle \
  --model YOUR_SELECTOR --selector-id YOUR_SELECTOR \
  --config pairwise-structured --n-orders 1 --order-seed 0 \
  --output-dir /tmp/new-selections
uv run --no-sync tastybench score selection /path/to/matching-scoring-bundle \
  --predictions /tmp/new-selections/predictions.jsonl --output /tmp/new-selection-scores.json
```

These model commands can incur provider costs. Use a provider authorized for the inputs; the default is OpenAI. For another supported HTTPS endpoint, supply `--base-url` and `--approved-host` with the exact hostname. Use an environment variable for the credential. One order matches the reported presentation protocol; additional orders are a separate experiment.

### Task 2: Generate and evaluate ideas with your executor model

Choose a **planner** to propose five ideas per task and an **executor** to implement their plans. Start with a bundle containing your task instructions. For generation, a pending bundle may have an empty `plans.jsonl`; use `tastybench bundle --label-state pending` with your problem records and that empty file. Audit results determine admission, not scores.

```bash
uv run --no-sync tastybench generate /path/to/task-bundle \
  --model YOUR_PLANNER --planner-id YOUR_PLANNER --n-ideas 5 \
  --output-dir /tmp/new-plans
uv run --no-sync tastybench audit /path/to/task-bundle \
  --plans /tmp/new-plans/plans.jsonl --model YOUR_AUDITOR --auditor-id YOUR_AUDITOR \
  --output-dir /tmp/new-audits
```

Implement the plans with your executor and grade the resulting submissions with the matching task verifiers. Use the [task adapters](docs/TASK_ADAPTERS.md) and [Harbor preflight](docs/FULL_EXECUTION.md) to validate prepared task specs and a run configuration. The command below consumes the resulting [reviewed normalized outcome records](docs/DATA_FORMAT.md#outcome-evidence); it does not generate outcomes itself. Use your original `problems.jsonl`, the plans just generated, and authoritative `outcomes.jsonl` from your evaluator.

```bash
uv run --no-sync tastybench bundle \
  --problems /path/to/task-bundle/problems.jsonl --plans /tmp/new-plans/plans.jsonl \
  --outcomes /path/to/outcomes.jsonl --label-state final \
  --dataset-version my-evaluation --output-dir /tmp/new-scoring-bundle
uv run --no-sync tastybench score generation /tmp/new-scoring-bundle \
  --output /tmp/new-generation-scores.json
```

## Main evaluation results

For the reported experiments, we used these models and graders:

1. **Planner:** GPT-5.6 Sol, Kimi K3, Muse Spark 1.2, Muse Spark 1.3, and Muse Wonder. Each generated five plans per task.
2. **Auditor+Executor+Reviewer:** GPT-5.6 Sol.
3. **Selector (Task 1):** GPT-5.6 Sol, Muse Wonder, Muse Spark 1.2, Muse Spark 1.3, Opus 5.5, and Kimi-K3.1-Pro.
4. **Approach-diversity judges:** GPT-5.6 Sol and Muse Wonder each used the [v3 rubric](docs/APPROACH_DIVERSITY.md) on all 93 tasks.


### Task 1 — ranking

The table compares selectors’ **Hit@1** on the same candidate groups:

| Selector | AIRS-Bench (85 groups) | MLGym (70 groups) | MLE-bench (310 groups) |
| --- | ---: | ---: | ---: |
| GPT-5.6 Sol | 35.3% | 61.4% | 41.3% |
| Muse Spark 1.2 | 29.4% | 54.3% | 39.0% |
| Muse Spark 1.3 | 28.2% | 60.0% | 41.9% |
| Muse Wonder | 35.3% | 61.4% | 41.0% |
| Opus 5.5 | 37.6% | 64.3% | 47.1% |
| Kimi-K3.1-Pro | 34.1% | 58.6% | 41.3% |
| Tie-aware chance | 25.4% | 58.3% | 41.1% |

Opus 5.5 used the Claude CLI rather than the provider API, with a generic system prompt and ten tools disallowed. The CLI extracted a JSON object from surrounding reply text on 9,287 of 9,324 recorded calls (99.6%). [Task 1 results](docs/TASK1_RESULTS.md) give the family breakdown and offline replay; the package’s `select` command does not reproduce the CLI setup.

### Task 2 — generation

**Execution coverage:** Of the **2,065 plans that passed the initial audit**, **1,486 were marked completed (72.0%)**. The other **579 received zero**: **293 timed out** and **286** had other terminal outcomes. The **260** initial audit exclusions also received zero. Among completed runs, **1,474** have measured rewards and **12** received zero for a missing or invalid submission. Task 1 and Task 2 use the same score labels.

The table compares **mean best-of-five normalized reward**. Each entry averages the highest plan reward per task within a family. The [score evidence](docs/RUN_SCOPE.md#score-evidence) distinguishes measured rewards from zeros assigned by the scoring rules.

| Planner | AIRS-Bench (17 tasks) | MLGym (14 tasks) | MLE-bench (62 tasks) |
| --- | ---: | ---: | ---: |
| GPT-5.6 Sol | 0.560 | 0.341 | 0.464 |
| Kimi K3 | 0.632 | 0.391 | 0.472 |
| Muse Spark 1.2 | 0.542 | 0.241 | 0.321 |
| Muse Spark 1.3 | 0.619 | 0.276 | 0.411 |
| Muse Wonder | 0.635 | 0.232 | 0.453 |

[Task 2 results](docs/TASK2_RESULTS.md) include all four metrics, coverage, and offline replay.

### Descriptive plan analysis — generated-plan scope after exclusions

![Audit feasibility by planner, family, and MLE complexity tier](assets/plan_feasibility_summary.png)

In the final bank, audit feasibility is **MLGym 97.7%, AIRS-Bench 90.8%, MLE-bench 86.3%**. These are the shares of generated plans the auditor judged compatible with the task constraints. Family-wide medians (MLGym/AIRS/MLE) are **595/671/688 words** and **13/14/16 steps**. Kimi and Wonder have longer AIRS plans than MLE plans; Wonder’s MLGym/AIRS step medians tie.

The [blog](blog_post/README.md) contains the narrative, granularity plot, and per-task heatmap. [PLAN_ANALYSIS.md](docs/PLAN_ANALYSIS.md) defines the selected generated-plan population, exact word/step/feasibility metrics, and read-only reproduction. [Aggregate/per-task JSON](assets/plan_analysis_summary.json) preserves source and scope hashes with denominators.

## Methods, data, and development

- [Blog](blog_post/README.md): motivation, end-to-end design, findings, and limitations; no code-running tutorial.
- [Approach diversity](docs/APPROACH_DIVERSITY.md): proposed-method partitions, saved annotation validation, and Task 2 identity checks.
- [Normalization/scoring methods](docs/METHODS_normalization_and_scoring.md): registry mappings, floor/exclusion/timeout policy, ties, and complete-task population.
- [API-check admission](docs/API_CHECK.md): conservative absent-API evidence, and original-result provenance.
- [Final prompt set](docs/PROMPTS.md): eight Markdown prompts, three executor-family overlays, resource assumptions, and custom overrides.
- [Data format](docs/DATA_FORMAT.md): bundle identities, schemas, hashes, and export contracts.
- [Reproduction](docs/REPRODUCTION.md): sealed references, comparison semantics, and the offline fixture.
- [Task adapters](docs/TASK_ADAPTERS.md) and [Harbor preflight](docs/FULL_EXECUTION.md): prepared-task validation and run configuration.
- [AGENTS.md](AGENTS.md): running the standalone package, interpreting replay, and using approved providers.

For the full developer suite, including Harbor SDK and plotting tests, use Python 3.12+ and install the test extras:

```bash
uv sync --frozen --extra dev --extra hf --extra analysis --extra execution
uv run --no-sync pytest -q
uv run --no-sync black --check tastybench tests examples scripts
uv run --no-sync isort --check-only tastybench tests examples scripts
```

The source code is MIT-licensed. The generated plan dataset is distributed separately under CC BY-NC 4.0 and the dataset’s access conditions; upstream task data retain their own terms.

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
