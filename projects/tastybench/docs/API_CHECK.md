# API-check admission policy

## Default and scope

The reviewed execution policy is **`method_swap_v2_apicheck`**. [Harbor preflight](FULL_EXECUTION.md) validates configuration without calling the auditor or running this check. It retains the v2 auditor/reviewer/taxonomy and the public host's fixed retry/deadline/fidelity gates, then adds a conservative check of an infeasible verdict's absent-API premises before the first executor step.

Admission determines whether execution begins; it does not change the Plan, provide a Task 1 selector configuration, or assign a performance score. Role-prompt metadata and execution-policy hashes are separate.

The standalone checker deliberately restricts what can be executed and what counts as evidence. Matching a policy name does not establish identical implementation or outcome behavior.

Use the exact configured policy and fingerprint for each run. Resume must not silently accept a different policy.

## Admission decision

1. Run the usual feasibility/safety audit and retain its original verdict.
2. If the audit call failed, or any safety flag exists, do not attempt to clear it through the API check.
3. For a well-formed `feasible=false` verdict without safety flags, make one additional call on the **same auditor model** using `auditor_extract_missing_api_claims.md`. It sees the reasons and package context, not the Plan. Extract typed premises about an absent attribute, parameter, callable, or package.
4. Require complete reason coverage and narrow evidence for the exact claimed absence. A mixed resource/data/behavior reason, missing quote or qualification, unknown claim, or malformed extraction cannot clear the verdict.
5. Check eligible premises against the **actual trial environment**, before any executor invocation. Claims, versions, task/snapshot bindings, and results must match exactly; a successful exit and complete bounded result set are required.
6. Clear the infeasible admission gate only if **every eligible premise for every reason is refuted**. Otherwise retain `aborted-infeasible`, including on malformed output, checker failure, unsupported sandbox, or check timeout. Genuine caller cancellation still propagates.

Only fully qualified, absence-only statements whose category matches the probe are eligible. A claim about a missing method cannot be cleared merely because a noncallable attribute exists; behavior/support claims and unqualified aliases remain uncheckable.

Every clearing record requires nonempty, correctly shaped checker/request/environment fingerprints and a policy-matching checker identity; claim type and the exact grammatical API referent must agree. A parameter claim cannot be cleared by finding an attribute of the same name. Empty or foreign provenance cannot be used by an injected callback to clear admission.

The original auditor verdict is preserved; the check's result does not retroactively make the auditor have said `feasible=true`. A successful admission check permits the ordinary reviewed implementation loop; it does not guarantee execution success or a positive score. Pre-step probes do not count as executor plan invocations.

## Conservative public checker

The checker does not evaluate model-provided code or call imported target functions. The public port uses bounded static inspection of installed distribution metadata/declarations, with only fixed trusted standard-library facts available as runtime evidence. It does **not execute third-party package initializers**, dynamic attributes, descriptors, or custom signature hooks. Conditional/rebound/ambiguous API definitions and uncertain export/version semantics remain uncheckable.

**Third-party API and package claims remain uncheckable.** Only fixed trusted standard-library facts may refute an absence assertion. The checker does not execute arbitrary imports or prove general plan feasibility.

The isolated probe uses the trial's interpreter with startup/path isolation, unprivileged execution and fail-closed socket/filesystem/process confinement. It must not expose executor credentials, read hidden grader/task inputs, modify shared task data, or take its authority from agent logs. Temporary probe inputs are private and cleanup is checked; unsupported isolation is an unsuccessful check, not a reason to widen permissions.

## Versions, evidence, and failure semantics

The effective policy binds the premise-extraction prompt, checker implementation/security contract, v2 rule/prompts/defaults, family overlays, retry settings, and budget behavior. Original audit and API-check evidence are retained in loop sidecars/trusted runtime metadata. Sanitized evidence is bounded; raw provider responses are not copied into public records or artifacts.

Frozen inputs retain their actual policy and evidence. Comparisons across policies must state which models, tasks, and evidence were used; changing the configuration is not permission to rescore or rewrite a source run.

Offline `tastybench audit` records the model judgment without allocating a container. Cached [normalized-reward scoring](METHODS_normalization_and_scoring.md) is separate from admission.

Cached and injected runner records with an explicit unresolved admission attempt must also retain `aborted-infeasible`, zero executor invocations, and zero completed plan steps. A checksum alone does not validate semantically contradictory admission evidence.

## Verification boundary

Regression tests must cover all-refuted clearing, mixed/partial/invalid premises, wrong or missing versions/bindings/results, duplicate identities/keys, safety flags, nonzero probe exit, isolation/cleanup errors, deadlines/cancellation, and verifier blocking before a completed reviewed plan. Tests use synthetic inputs and mocked environments; no canonical plans are re-audited, and no real benchmark fleet or provider calls are authorized by this documentation.
