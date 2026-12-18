# Public data and export contract

## Scored benchmark download

The Hugging Face release contains 15 JSONL shards at `data/<family>/<planner_id>.jsonl`. Each row contains its plan identity, the Plan and its hash, the effective `normalized_reward` in `[0, 1]`, `initial_audit`, `execution_status`, and `reward_evidence`. The final labels distinguish `measured`, `status_floor`, and `submission_floor`. A measured zero is not a floor, and `completed` does not by itself establish a measurement.

`replay.jsonl` contains one row per planner–task group. It binds each row to five Plan hashes and carries the five saved selector rankings, both approach-diversity judge counts, and the MLE-bench difficulty tier where applicable. `replay_task1_kimi_k31_pro.jsonl` contains the Kimi-K3.1-Pro rankings for the same groups, with `family`, `planner_id`, `task_id`, `plan_hashes`, and `ranking` on each row. `replay_manifest.json` checksums the shards and original sidecar in `files`, and the Kimi-K3.1-Pro sidecar in `task1_selector_extensions`. [Benchmark-table replay](../README.md#reproduce-task-1-scores) reads this layout directly. It is distinct from the scoring bundle below and does not provide full task instructions or an independent scoring reference.

## Bundle schema and hashes

`dataset.json` declares `schema_version: tastybench-dataset`, a `dataset_version`, `label_state: pending|final`, and `files`, a map of filenames to SHA256 hashes. The files are `problems.jsonl`, `plans.jsonl`, and optional `outcomes.jsonl`. The reader validates schemas, duplicates, checksums, references, and Plan hashes.

Each plan identity is `(family, task_id, planner_id, idea_index)`; an outcome must match that identity and the exact Plan SHA1. A problem identity is `(family, task_id)`. Family qualification prevents task-name collisions across banks. SHA1 preserves the existing Plan contract; SHA256 protects bundle content. Neither hash is a substitute for reviewing what may be distributed.

`final` means every plan has a terminal outcome record. It does not certify scientific comparability. Strict scoring also requires complete, unmixed `(judge_policy_hash, taxonomy_hash, defaults_hash, execution_protocol)` evidence. Record provenance for the actual run; do not fill fields from today's default settings. Use separately labeled provisional analysis if evidence is incomplete.

An absent per-trial provenance field may use explicit, consistent fleet evidence. A present JSON null means unknown actual-run evidence and is not replaced by a fleet declaration. Contradictory provenance cannot be made comparable by using diagnostic mode.

A completed record without a normalized reward is missing grading evidence unless it records a confirmed submission fault. Strict scoring rejects unexplained missing grades; diagnostics exclude them. A grading-failure marker denotes missing evidence even if the row carries a zero label. The final exporter rejects the marker.

Numeric scores must be finite; normalized rewards lie in `[0,1]`. Unknown statuses fail validation. Missing results are not completed zero scores. Raw trajectories, hidden reasoning, credentials, internal storage paths, and duplicated Plan text are not part of this format.

## Outcome evidence

- `normalized_reward`: the completed plan’s normalized verifier reward in `[0,1]`. An assigned floor is not a stored grader reward.
- `submission_failure`: optional `submission_missing` or `invalid_submission`, supported only for completed execution with positive recorded executor steps and no grader scores. The scorer assigns zero and reports `submission_floor`. The exporter derives this field from a matching terminal trial’s recognized submission-fault receipt and does not copy the raw receipt text.
- `n_executor_steps` and `executor_step_count_version`: count and version of reviewed executor invocations, not accepted plan steps. An absent count is not a recorded zero.
- `audit_outcome`: original `feasible`, `infeasible`, `safety_flag`, or `auditor_error` evidence; `audit-excluded` requires an explicit non-feasible audit outcome and no executor steps. A known separate-verifier infrastructure failure is `verifier-error`, with the reviewed invocations retained and no graded score.
- `normalization_registry_hash`: SHA256 of the task-specific grading/normalization metadata. Strict evaluation requires a consistent registry for each task and present step-count and execution/judge provenance. Mixed known registries for one task are refused.

Use `tastybench bundle` with the original problems and Plans and their authoritative outcomes. Where starting from raw verifier evidence, use the matching reviewed task registry. Do not fill missing execution evidence or write into the source bundle.

## Prediction protocol evidence

Full-execution outcomes additionally carry task/environment/reference/settings fingerprints, with protocol identity stored separately from per-task evidence. Replication outputs are separate per replica rather than duplicate plan identities. A final bundle still needs explicit reconciliation/review; full execution does not auto-publish or promote imported labels to canonical status.

Predictions contain family/task/planner/selector identity, the selection configuration, and actual candidate indices. The model-backed selector uses pairwise-structured. For final bundles it uses the scorer’s complete-task cohort, keeps all five scored candidates including assigned floors, and does not show execution labels to the selector. Record `order_index`, `order_seed`, `presentation_order`, `prompt_variant`, `template_hash`, and `prompt_hash` for reproducible ranking measurements.

Predictions also contain `candidate_ids` and `input_hash`, a SHA256 binding group identity, original instruction, installed-package description, and the selected candidate Plan hashes. Compute it at prediction time with `prediction_input_hash`; it intentionally excludes outcome labels and dataset version so legitimate label finalization is compatible. The scorer rejects content mismatches and a changed candidate set. Unbound predictions are only admitted under explicit provisional analysis; they cannot yield a nonprovisional score.

`template_hash` identifies the shared instruction template; `prompt_hash` fingerprints rendered task/plan content. Group metrics by template/variant/seed—not rendered prompt hashes, which change by task and permutation. Explicit variants are evaluated separately. Replicas are averaged within tasks before task-level bootstrap. The seeded intervals do not change when saved prediction rows are reordered.

## Approach-diversity annotation layer

The saved approach-diversity layer is separate from outcomes. Source `per_idea` rows key on `(planner_slot, task_id, idea_index)` within a family file; attach family and use all four fields for a duplicate-free exact Task2-population join. `cluster_index` is local to the planner/task/judge pass, and `cluster_label` is descriptive free text, not a controlled vocabulary or global approach ID. Saved source rows lack judged Plan/prompt hashes; a Plan hash derived from the joined fleet is population evidence, not retrospective judge-input proof. See [APPROACH_DIVERSITY.md](APPROACH_DIVERSITY.md) for validation, namespace, denominator, and opt-in export requirements. No core OutcomeRecord/reward fields are replaced by the annotations.

## Read-only export preflight

The collection exporter supports a normalized source bank containing `plan_manifest.json`, `audit_manifest.json`, plan files, and optionally an ended `fleet_manifest.json` with terminal trial paths. It is an explicit projection tool, not a discovery/approval tool. It never copies raw audits, logs, trajectories, provider responses, or source git history.

For export selection, use the [retained task list](../assets/release_tasks.json) to populate `ExportScope.tasks`. The final bank has 62 MLE-bench tasks and 93 tasks overall. `scripts/plan_scope.json` describes exclusions for analysis, not the `ExportScope` schema.

Example scope (synthetic, not a recommended task subset):

```json
{
  "dataset_version": "synthetic-export-1",
  "tasks": {"synthetic": ["toy"]},
  "planner_ids": ["toy-planner"],
  "n_ideas": 3,
  "source_urls": {"synthetic/toy": "https://example.org/toy"},
  "installed_packages": {"synthetic": "Python and the task's stated public packages"}
}
```

```bash
uv run --no-sync tastybench export /path/to/source \
  --scope scope.json --task-root synthetic=/path/to/tasks
```

Without `--output-dir` this only validates and returns a compact inventory. Adding an output directory writes a new pending bundle outside all source roots; existing destinations are refused. Source plan/audit manifests, plan hashes, audit identity/hash, complete candidate groups, and internal-reference/possible-credential checks are enforced.

`--include-outcomes` additionally requires ended fleets, matching terminal trial/plan identities, and no duplicate/stale manifest records. Open collection, errors lacking terminal results, duplicate retries/shards, source path escapes, or manifests changing during the read are refused. Reconcile source shards and choose final attempts before invoking it. The tool cannot prove an entire mutable run tree is immutable; use a reviewed snapshot, especially before final publication.

Final execution metadata still needs explicit release preparation: the existing source trial projection does not invent an execution-protocol identifier or missing policy/default hashes. If imported provenance is incomplete, strict scoring refuses it and provisional analysis remains the only supported path. This gate is intentional, not a license to guess metadata.

## Export/release review still required

The output is not automatically approved for publication. The caller must validate the artifact allowlist, permitted model/task scope, actual data rights/access configuration, any release-wide output-count rule, first-party model disclosure, and all data/figure/example copies. The exporter does not embed private review documents, their text, or an inferred legal threshold.

If scientific plan content contains a private reference, the exporter rejects it; it does not rewrite the already executed plan and pretend its hash/outcome is unchanged. A reviewed public projection must preserve meaning and provenance, or changed plans require separately labeled new outcomes.

A pending plans-only export can be prepared independently of execution. Final outcome labels, scoring/analysis, metrics/figures, and release publication wait for the reconciled final snapshot. No source collection is overwritten by this workflow.
