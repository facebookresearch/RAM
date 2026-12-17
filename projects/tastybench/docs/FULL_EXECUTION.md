# Harbor preflight and run configuration

In this release, `run-trial`, `run-fleet`, and `replicate` are read-only preflight commands. They validate inputs but do not launch execution: the package does not include a live executor broker. The preflight targets public Harbor `0.24.0` and OpenCode `1.19.5`. Offline scoring and explicitly requested `generate`, `audit`, and `select` remain available.

The reported 93-task benchmark used `method_swap_v2` without API-check admission. The standalone `ExecutionSettings` instead validates `method_swap_v2_apicheck`; a successful preflight does not reproduce the historical execution setup.

```bash
cd projects/tastybench
uv sync --frozen --extra execution --extra dev
uv run --no-sync tastybench run-trial --help
```

## Prepared task and policy boundary

A task spec JSON is an explicit, reviewed declaration of a local Harbor-format task. It contains family/local task ID, task directory, a complete bounded file manifest, original instruction/package declarations, submission artifacts, CPU/GPU requirements, reward key, metric direction, and finite reference scores. Relative task directories resolve relative to the JSON file. [TASK_ADAPTERS.md](TASK_ADAPTERS.md) describes the AIRS-Bench/MLGym/MLE-bench preparation boundary; upstream datasets/converters are acquired and prepared separately, never copied into this repo as a task bank.

```bash
uv run --no-sync tastybench task-info --task-spec task.json
```

The public bridge only accepts supported single-step Linux Harbor tasks with an explicitly separate verifier. Compose/host bind overlays, unsafe host env interpolation, MCP/skills extensions, shared grading, ambiguous submission paths, source symlinks/undeclared assets, and unsupported configurations are rejected. Prepared-task validation checks the declarations and local files.

The recorded benchmark used Harbor’s shared verifier environment. See [score evidence](RUN_SCOPE.md#score-evidence). Preflight validates the task and role configuration.

The model-free synthetic fixture intentionally uses no-network containers. Its direct smoke proves separate-container artifact/verification behavior, not live OpenCode/provider connectivity or original-bank numerical parity.

Respect the [final task scope](RUN_SCOPE.md): the final MLE-bench bank retains 62 tasks and omits the 13 with unsettled outcomes. A prepared task does not override experiment selection.

## Execution configuration

Use a JSON configuration containing fixed `executor`, `auditor`, and `reviewer` public ProviderConfig values. Roles are fixed for every plan in a fleet. Credentials are environment variables only:

```json
{
  "executor": {"model":"YOUR_EXECUTOR","api_key_env":"EXECUTOR_API_KEY","transport":"responses","base_url":"https://api.openai.com/v1"},
  "auditor": {"model":"YOUR_AUDITOR","api_key_env":"AUDITOR_API_KEY","transport":"responses","base_url":"https://api.openai.com/v1"},
  "reviewer": {"model":"YOUR_REVIEWER","api_key_env":"REVIEWER_API_KEY","transport":"responses","base_url":"https://api.openai.com/v1"},
  "policy_name":"method_swap_v2_apicheck",
  "backend":"podman",
  "cpus":2,
  "memory_mb":8192,
  "gpus":0,
  "trial_timeout_sec":18000,
  "per_step_timeout_sec":3600,
  "setup_timeout_sec":600,
  "verifier_timeout_sec":600,
  "opencode_version":"1.19.5"
}
```

For model-facing host calls, configure role credentials through their named environment variables. Each role requires HTTPS on port 443. To use another permitted provider, add its exact hostname to that role’s `approved_hosts` list alongside `base_url`; the default allows only `api.openai.com`. A preflight, test, or offline scoring command does not call models.

`method_swap_v2_apicheck` combines the auditor, reviewer, executor templates, and absent-API admission check. The packaged [`plan_fidelity_review_rules.json`](../tastybench/execution/policies/plan_fidelity_review_rules.json) defines how reviewers classify deviations from the plan. [`executor_reproducibility_defaults.json`](../tastybench/execution/policies/executor_reproducibility_defaults.json) defines defaults such as seeds, thread counts, validation splits, convergence, and ranking tie-breaks. The filenames are separate from the version IDs recorded in results. The bundled audit assumes five hours, installed-package context, and a task-specific pickle contract; bootstrap assumes the declared shared-memory and network resources. Incompatible static contracts require explicit custom auditor and executor templates. Overrides and all outcome-affecting retry, deadline, and rule settings change the effective policy fingerprint. See [prompt contracts](PROMPTS.md).

The three executor-family YAML overlays apply operational system/submission guidance and reviewed-turn continuation/shutdown messages, with `public_reviewed_family_overlay_v1` hashing this mapping. Near-deadline shutdown guidance uses a 600-second threshold by default; it is not a separate unreviewed model call. Override or explicitly disable a family through the reviewed `family_prompts_file` mapping when its artifact/workspace contract differs. Bundled CSV guidance must match the verifier's declared collection target; task-specific guidance never changes the verifier or security policy. See [PROMPTS.md](PROMPTS.md) for resource assumptions, the exact four keys, and mapping/override details.

The `public_guard_v1` inherited-fault rule discounts a fault first inherited at a different plan step once at that step; repeated uncorrected retries then count. This is explicitly versioned public behavior, not a silent claim of byte/numeric parity with the private guard. Missing review below a configurable infra ceiling retries the same step, never advances without a model judgment.

## API-check admission

The execution policy is **`method_swap_v2_apicheck`**: an infeasible verdict without safety/infra errors gets a typed-premise extraction call on the same auditor model, then a bounded in-container absence check before the first executor step. Every reason and premise must be refuted; ambiguous evidence, malformed output, nonzero exit, timeout, or unsupported isolation leaves `aborted-infeasible` standing. The original verdict and check outcome are separately retained, and the check never changes the Plan. See [API_CHECK.md](API_CHECK.md) for the conservative public checker, provenance, and source-parity limitations: the release probe refutes only fixed trusted standard-library facts; third-party API claims remain uncheckable.

The package contains six role templates, two auxiliary prompts, and three family overlays. Execution does not automatically call a diversity judge.

## Preflight one plan or a bounded fleet

These commands validate the selected task specs and run configuration without allocating environments, contacting models, or writing results:

```bash
uv run --no-sync tastybench run-trial /path/to/bundle \
  --task-spec task.json --execution-config execution.json \
  --family mlgym --task-id TASK_ID --planner-id PLANNER --idea-index 0 \
  --output-dir /tmp/new-tastybench-trial

uv run --no-sync tastybench run-fleet /path/to/bundle \
  --task-spec task1.json --task-spec task2.json --execution-config execution.json \
  --workers 2 --output-dir /tmp/new-tastybench-fleet
```

Only explicitly selected plans are run; source bundle/task trees are immutable inputs. Output directories must be new and outside input trees. Workers are bounded (default one); size concurrency for the host/container memory allocation, not CPU count. A GPU task cannot silently fall back to a CPU allocation.

Each trial admits a plan through the feasibility/safety auditor, then invokes OpenCode once per plan step. Accepted review advances the step; noncompliance injects the correction and retries the same index. Consecutive and total limits are disjunctive. Taxonomy gaps terminate immediately at a planner-fault zero; network/parse/no-evidence failures remain infrastructure failures, not fictitious compliant judgments.

The host agent instance owns loop state and publishes trusted metadata through Harbor's AgentContext. It never reads agent-writable logs to decide success. No unsafe permission-bypass or thinking-output flags are used. Only normal allowed task tools are configured; visible text/tool observations are sanitized, hidden reasoning is discarded. Actual pip-freeze and effective environment configuration are captured and hashed. An explicit complete-snapshot declaration is validated; informal requirements remain advisory rather than being assumed exhaustive.

The pre-verification hook requires every bound plan step to complete. Task-specific normalizers map trusted raw evidence to `normalized_reward`. Missing or malformed verifier evidence and the grading-failure sentinel do not count as measured grades or planner-fault zeros.

`n_executor_steps` counts actual executor invocations, including the terminal attempt, under `reviewed_executor_invocations_v1`. The outcome separately records the original audit result and the task’s normalization registry hash. Timeout floors apply to a known reviewed-execution deadline, not a setup, audit, or positively identified separate-verifier timeout; missing lifecycle evidence is not a fabricated zero-step executor timeout. `n_plan_steps_completed` counts accepted plan indices. These are different quantities. `executor_prompt_hash` identifies the source/bootstrap template; trusted agent metadata separately records `bootstrap_payload_hash` and per-turn `step_payload_hashes` after redaction. The loop's pre-redaction step-template hash is not mislabeled as a transmitted payload hash. The explicit complete-OpenCode-turn budget addendum and host retry addendum are included in the policy hash; the source template's per-tool-call and two-consecutive wording is not silently rewritten.

## Results, replication, and resume

Fleet labels belong in a `tastybench-dataset` bundle with the original problems and Plans and one `outcomes-replica-N.jsonl` per bundle. Keep replicas separate. Resume requires matching task, policy, registry, plan, and settings fingerprints.

```bash
uv run --no-sync tastybench replicate /path/to/bundle \
  --task-spec task.json --execution-config execution.json --replicas 3 \
  --output-dir /tmp/new-tastybench-replicates
```

Each replica is separately identified, not pooled as duplicate plan identities. LLM stochasticity is not claimed deterministic; replication measures it at the fixed declared protocol/budget.

The run orchestration’s resume contract requires an identical run fingerprint, policy/config/input/task hashes, valid payload checksum, matching loop/status evidence, and revalidated grade metadata. Mutated cached policy/protocol/settings or grades are rejected, not silently reused. This is integrity checking, not a signature against a malicious operator who controls all files. Reconcile and review outputs before making a final public dataset; ordinary model-version/image-tag reproducibility limits remain explicit when exact upstream digests are unknown.

No automatic publication or canonical-label promotion is performed. Import/bundle results deliberately using the existing data tools after final execution/provenance review. Actual original-bank validation, real provider access, final analysis/blog, and publication remain separate release gates.

## Test coverage

The full suite adds source-independent guard/role/deadline tests, manifest/reference/grade adversarial cases, CLI dry-run and resume-tamper cases, actual public SDK configuration/factory/lifecycle tests with fake environments, and a model-free native container smoke. Coverage includes both success and failure paths. Live model calls, full benchmark data, and active production jobs are not test fixtures.

```bash
uv run --no-sync pytest --cov=tastybench.execution --cov-branch \
  --cov-report=term-missing --cov-report=json:/tmp/tastybench-full-coverage.json
```
