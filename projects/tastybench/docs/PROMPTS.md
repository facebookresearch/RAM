# Final prompt set and executor-family overlays

The live inventory is **six role Markdown templates plus API-check premise extraction, approach-diversity judging, and three executor-family YAML overlays**. The standalone package exposes only `pairwise-structured` selection. This does not imply the final research run used only that configuration.

## Six role templates and separately versioned auxiliaries

All reside in `tastybench/prompt_templates/`:

| File | Role |
| --- | --- |
| `planner_generate_plan.md` | Plan generation, including the installed-package/requirements context |
| `auditor_screen_plan.md` | Feasibility/safety gate, with installed-package/requirements context |
| `reviewer_check_step_fidelity.md` | Plan compliance review |
| `executor_system_context.md` | Executor bootstrap/system context |
| `executor_implement_step.md` | One assigned plan-step message |
| `selector_compare_plan_pair.md` | The exercised Task 1 selector configuration |
| `auditor_extract_missing_api_claims.md` | Additional typed-premise extraction call for the API-check admission policy; not another selector |
| `diversity_judge_cluster_methods.md` | Separate approach-partition judge over proposed methods; records the axes that justify splits |

The observed source and packaged file hashes are recorded in `provenance.json`. Packaged filenames describe what each prompt does. The recorded protocol IDs and hashes identify what was used for evaluation; renaming a resource does not change them.

Model-facing role templates are identified by `final_v2`; the execution judge policy is `method_swap_v2_apicheck`. An explicit override is labeled `custom`. Resumption requires the matching prompt, settings, and input fingerprints.

The approach-diversity prompt is a historical snapshot and has a separately recorded observed file hash. This package does not render it with `str.format()` or launch new diversity judgments. The JSON example and the reference to the earlier v2 rule are preserved verbatim so the hash still identifies the observed file. A prompt version in a saved diversity result is not proof of its per-call rendered input. The inventory has eight Markdown prompts and three family overlays.

## Separate YAML layer: all four keys matter

The live `airsbench.yaml`, `mlebench.yaml`, and `mlgym.yaml` each contain:

- `system_prompt_append`: family-specific workspace, data, artifact, and operational guidance.
- `continue_msg`: continuation guidance.
- `shutdown_msg`: near-deadline/finalization guidance.
- `submission_rule`: the family-specific rule inserted into the bootstrap placeholder.

In the research source, the family overlay replaces the OpenCode system append and agent-loop continue/shutdown kwargs; a separate helper renders `submission_rule` into the bootstrap. These files are not planner/auditor templates. Their private implementation comments are omitted from the package, while the four model-facing string values are preserved exactly and hashed. The packaged overlays give task-specific artifact instructions without requiring the executor to write a baseline before the first assigned step. Overlay hashes belong to new preflight configurations; replay uses the recorded benchmark decisions and does not rerender them.

AIRS points to `submission.csv` in its own task directory. MLE points to `/app/submission.csv` matching the sample header/rows. MLGym defers to the task's exact artifact/signature rather than assuming one format for every task. A missing family overlay must not borrow another family's artifact instructions.

The public bridge uses the explicitly versioned **`public_reviewed_family_overlay_v1`** mapping: family system text augments the bootstrap, the submission rule is rendered there, and continuation/shutdown guidance is incorporated into bounded, reviewed step invocations. Continuation applies after the first invocation; shutdown applies only when the remaining budget is at or below `family_shutdown_threshold_sec` (default 600 seconds), not merely because a step is last. It does not launch an extra unreviewed “keep improving” model call. Host plan fidelity, deadline, and separate-verifier gates remain authoritative. This describes the standalone SDK mapping exercised in model-free tests. Effective protocol/selected-overlay hashes and payload provenance distinguish it.

For a different executor-family contract, `family_prompts_file` names a reviewed YAML `families` mapping containing all four keys for each overridden family. A `null` value explicitly disables that family's overlay; the generic submission fallback then defers to the task instruction rather than borrowing another family's text. Overrides/disabling and a changed shutdown threshold mark the policy custom and alter its fingerprint. Bundled or retained CSV overlays must match the full declared verifier collection path, not only its basename; retained `/app`-bearing guidance still requires that workspace even after partial overrides. Operational `instruction.md`/`timer.sh` prerequisites must exist in the isolated task workspace; missing prerequisites fail before model calls rather than being silently ignored.

## Requirements context and resource assumptions

Generation substitutes `ProblemRecord.installed_packages` into its final prompt. Auditing appends that context together with the original instruction and Plan; execution auditing can use the actual container package snapshot. A declared `requirements.txt` is a lower bound, not proof of the complete installed environment. Preserve which source/version the context represents; do not invent absent packages or silently use another family's list.

The bundled templates declare specific constraints: generation specifies 5 MB, `data/split/`, and no network/checkpoints; auditing specifies five hours and a task-specific pickle cap; the structured selector mentions five hours and one H200; bootstrap mentions `/app` and 64 MiB shared memory. The family CSV/task-specific overlays do **not** erase contradictory base assumptions. Real tasks with a different format, budget, workdir, or network contract need explicitly reviewed custom inputs rather than a silent substitution. The package rejects incompatible/ambiguous evidence instead of silently changing the source prompt.

These are conservative text checks, not a complete natural-language resource parser. Equivalent or ambiguous declarations can require a custom template. Executor-phase `PIP_NO_INDEX`/`HF_HUB_OFFLINE` flags limit those clients; they are not blanket egress enforcement. The task/provider network boundary stays separate and is never widened to satisfy a prompt.

## Custom overrides and provenance

Generation/audit/selection accept an explicit `--prompt-override` for a reviewed different task contract; new selection still uses only pairwise-structured. Generation placeholders are `task_instruction` and `installed_packages`; pairwise placeholders are `task_instruction`, `plan_a`, and `plan_b`. Audit text is followed by task/package/Plan context.

Full execution defaults to `policy_name="method_swap_v2_apicheck"` with explicit custom files. Incompatible static contracts require both custom auditor and executor text. Bootstrap overrides retain the eight plain trusted placeholders `container_spec`, `per_call_limit`, `trial_wall_limit`, `submission_rule`, `problem`, `proposed_method`, `steps`, and `defaults`; reviewer overrides retain `plan`, `taxonomy`, and `defaults`. Nonempty format specs/conversions and unknown placeholders are rejected in preflight.

The source bootstrap speaks of individual tool-call limits; the public host enforces a complete OpenCode invocation limit. An explicit hashed addendum makes that difference authoritative. A second addendum records the host retry guard rather than silently editing the reviewer template's two-consecutive sentence. Template-only `executor_prompt_hash` is distinct from post-redaction bootstrap and step payload hashes in trusted runtime metadata.

Prompt-set versions and judge-policy hashes are independent of the [normalized-reward scoring contract](METHODS_normalization_and_scoring.md).
