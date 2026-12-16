# Approach diversity: metric, snapshot, and Task 2 joins

## Definition

**Judged approach diversity** measures how many distinct approaches appear among a group of generated ideas. A judge sees all proposed methods for one group and partitions them by input representation, model family, and problem formulation. It does not judge novelty, quality, or expected performance.

For a successfully judged group:

- `N = len(judged_indices)`: ideas actually shown to the judge, not necessarily the nominal fleet candidate count.
- `K = len(clusters)`: distinct approaches in the valid partition.
- **`approach_diversity_of_n = K / N`**.

With five ideas, the range is **0.2–1.0**: one shared approach is 0.2; five distinct approaches is 1.0. It is **not** rescaled as `(K-1)/(N-1)`. Groups with fewer than two readable ideas are undefined in this protocol. Source judge/parse failures are missing measurements and coverage errors, never zero diversity.

Lexical method diversity (`diversity_of_n`) measures wording using mean pairwise Euclidean distance on L2-normalized word-trigram vectors over the scored Task 2 ideas, ranging from 0 to √2. Reward spread and mean best-of-five describe execution, not the breadth of proposed approaches. Generation has no built-in random baseline. Reordering leaves lexical distance and reward statistics unchanged; it also leaves `K/N` unchanged for a fixed partition, though the judge itself may respond to presentation order.

## Judging contract and limitations

The packaged `diversity_judge_cluster_methods.md` defines the grouping granularity and response schema for the saved `approach_diversity_v3` protocol. Its observed SHA256 is `7105cb8b86f2886c45eff0a04fb77964b38a8160c4892fc2acde509f6e89c410`; that identifies the file, not the bytes used for every saved request.

The judge receives each idea's **`proposed_method`**, not its full step list, execution logs, or outcome labels. The rubric treats hyperparameters, loss changes, and fixed transforms of shared inputs as tuning. A new input modality, a change to the formulation, or a change in model family can justify a split. For ensembles, compare the set of model families, not the number of members or their weights. A successful partition records its justifying `split_axes`: empty for a single cluster and nonempty otherwise.

The inspected source resolves task instruction when possible and otherwise supplies the first idea's `problem_statement` explicitly marked as the author's restatement. Thus task context is not guaranteed to be the original benchmark instruction. The rubric separates an underspecified idea only when it cannot be placed on any of its three axes. These are model-dependent method judgments, not an objective taxonomy or a quality guarantee.

The prompt asks for labels of at most eight words; the source parser does not itself enforce that word limit. All labels in the supplied snapshot meet it. Labels remain free text regardless.

The saved records are normalized source outputs: the original parser coerces index and label types. A strict offline importer can validate the stored partition, not retroactively certify the original raw judge reply or its parsing.

## Saved snapshot and population

GPT-5.6 Sol and Muse Wonder each judged the same 93-task benchmark bank in separate v3 passes. The plotted results and annotations use the GPT-5.6 Sol pass; counts below are for one pass, not pooled across judges:

- **AIRS-Bench:** 17 tasks, 85 planner–task groups, 425 per-idea annotations.
- **MLGym:** 14 tasks, 70 groups, 350 annotations.
- **MLE-bench:** 62 tasks, 310 groups, 1,550 annotations.
- **Total:** **93 tasks, 465 groups, 2,325 annotations**; five planners and five ideas per group, all judged successfully.

The 2,325 idea identities match the Task 2 fleet, including on tasks with grading failures. The join supplies the fleet’s Plan hashes; it does not prove which text the judge saw.

Mean judged approach diversity (`K/5`) for the GPT-5.6 Sol pass:

| Source planner | AIRS-Bench (17 tasks) | MLGym (14 tasks) | MLE-bench (62 tasks) |
| --- | ---: | ---: | ---: |
| GPT-5.6 Sol | 0.341 | 0.257 | 0.342 |
| Kimi K3 | 0.412 | 0.214 | 0.348 |
| Muse Spark 1.2 | 0.424 | 0.200 | 0.306 |
| Muse Spark 1.3 | 0.341 | 0.200 | 0.306 |
| Muse Wonder | 0.400 | 0.229 | 0.284 |

[Means by planner](../assets/approach_diversity_means.png) · [Group counts by approach count](../assets/approach_diversity_distribution.png) · [Aggregate results](../assets/approach_diversity_summary.json).

The [Muse Wonder aggregate and matched count-agreement evidence](../assets/approach_diversity_muse_wonder_summary.json) cover the same 465 groups. Muse Wonder agreed with GPT-5.6 Sol on the **number** of clusters in 394 groups (84.7%); 454/465 (97.6%) were within one cluster. Cohen’s κ was 0.706 (unweighted) and 0.809 (quadratic-weighted). Average cluster counts were 1.574 for GPT-5.6 Sol and 1.426 for Muse Wonder. This is agreement on counts, not evidence that the two judges agreed on the partition or on free-text labels.

## Per-group and per-idea validation

A successful group must contain a valid partition of **positions** `0..N-1`: nonempty clusters, every position once, no missing, repeated, non-integer, Boolean, or out-of-range members. Labels align with the cluster order. `judged_indices` contains the actual idea IDs in presentation order and must be unique.

`clusters` refers to positions in `judged_indices`, not directly to idea IDs. If `judged_indices=[1,3,7]` and `clusters=[[0,2],[1]]`, ideas 1 and 7 map to cluster 0, and idea 3 maps to cluster 1. This remapping is mandatory even though the supplied snapshot uses `[0,1,2,3,4]` throughout.

`per_idea` must be the exact, duplicate-free expansion of successful partitions, with matching `cluster_index` and `cluster_label`. Recompute `K`, `K/N`, per-planner means, one-approach/all-distinct percentages, and family means from validated groups; do not trust supplied aggregate fields alone. Retain unsuccessful groups in coverage diagnostics and distinguish nominal, actually judged, and annotated candidate counts.

## Join contract for Task 2

The source row key is `(planner_slot, task_id, idea_index)` within one family file. Attach the independently validated family and join on **`(family, planner_slot, task_id, idea_index)`** to the **same snapshot's** Task 2 fleet population. Include judge identity, prompt version, and snapshot/file hashes in the annotation namespace; a different judge/pass is not the same annotation layer.

- Require unique keys and an exact annotation-to-successfully-judged-idea match; report missing/extra keys rather than dropping rows.
- Check the full diversity group/task/planner/candidate population against the fleet before joining.
- A matching fleet supplies the Plan hash of the joined idea. That is **derived Task 2 population evidence**, not a hash stored by the original diversity judge.
- Cluster identity is **group-local**: `(family, planner_slot, task_id, judge/pass, cluster_index)`. Cluster 0 in two different groups does not identify the same approach.
- `cluster_label` is descriptive free text, **not a controlled vocabulary**. Do not build cross-task category counts by string matching, merge synonyms, canonicalize labels, or treat identical labels as semantic equivalence without a separately specified taxonomy/annotation process.

A matching string is not a shared category: two clusters with identical labels remain two clusters if the partition says so. Do not deduplicate or count approach classes by unique label text.

Named-file import also checks that the declared run directory matches the selected family snapshot and that the saved timestamp is timezone-qualified. Contradictory metadata must be rejected rather than silently joined; relocation, if supported, is an explicit recorded mode, not inferred proof of content binding.

The saved diversity files contain no judged-Plan hash or per-call rendered-prompt hash. Their identity join cannot certify that the exact Task 2 Plan content was what the judge saw. Observed prompt/file hashes are recorded without inventing judge-input provenance. Keep this **identity-only binding** limitation explicit in cached reproduction or release metadata.

No Task 2 performance-versus-diversity claim is inferred here. Such analysis needs the exact matched outcome/normalization/policy population and an explicitly defined aggregation; joining descriptive labels is not itself evidence of causal performance effects.

## Recompute saved results without judge calls

From `projects/tastybench`, point at the permitted saved three-family run and use a new output directory outside all inputs:

```bash
uv sync --frozen --extra dev --extra analysis
uv run --no-sync python scripts/analyze_diversity_results.py \
  --run-dir "$TASTYBENCH_DIVERSITY_RUN" \
  --scope scripts/plan_scope.json \
  --output-dir /tmp/new-tastybench-diversity
```

To verify the Muse Wonder summary, run the same command into a different output directory with `--judge muse_wonder --compare-judge gpt_5_6_sol`. Agreement requires both judges to cover the same fully judged groups and idea identities.

The adapter reads each judge’s untagged `score_approach_diversity__<judge>__approach_diversity_v3.json` in each family. The packaged prompt is the default; an explicit `--prompt` selects another observed file for fingerprinting, not a new judge call. The adapter requires each source's declared `run_dir` to match its actual selected family directory and a timezone-qualified timestamp. It does not silently relocate or relabel raw score files.

The output contains `approach_diversity_summary.json`, a mean-K plot pair, and a **raw group-count** plot pair (`approach_diversity_distribution.png/.svg`): K=1–5, successful group counts, source-model colors, MLGym/AIRS/MLE/Pooled panels. Pooled bins sum the same family groups, not independent replicas. No free-text labels or rationales are exported by default.

Append **`--annotations-output`** only to explicitly write `approach_diversity_annotations.jsonl` with the per-idea identity-only joins and group-local free labels. It is a separate sidecar, not a replacement for core bundle/outcome files. The generic join helper can also join a supplied annotation layer to an explicitly matched population; when using public bundles, map the source `planner_slot` through the bundle's declared `planner_id` identity, never by guessing from display labels.

## Public output boundary

The offline adapter emits validated aggregate metrics and figures without raw rationales, provider errors, private paths, or free-text labels. Per-idea annotation export is separately opt-in and retains labels as untrusted descriptive data with their group-local namespace and binding caveat. It does not mutate source files, re-judge ideas, read trial logs, or call a model.

See [RUN_SCOPE.md](RUN_SCOPE.md) for active task exclusions, [METHODS_normalization_and_scoring.md](METHODS_normalization_and_scoring.md) for Task 2 reward metrics, and [DATA_FORMAT.md](DATA_FORMAT.md) for frozen identity/provenance requirements.
