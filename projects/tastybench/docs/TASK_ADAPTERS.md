# Public prepared-task adapters and reference grading

`tastybench.execution.tasks` accepts **caller-prepared, single-step Linux Harbor
format tasks** for `airsbench`, `mlgym`, and `mlebench`. Registration is explicit;
it does not discover a private bank, download data, run upstream converters, or
supply original task records. `synthetic` is also supported for offline tests.

This is a public preparation/validation boundary, **not validation of all
original task-bank converters or numerical parity with their graders**. A valid
manifest proves the stated content/metadata checks, not that datasets were
correctly prepared, packages actually installed, holdouts sealed, or an image
built/pulled successfully. Original benchmark protocols may differ from this
separate-verifier protocol.

## Prepare outside TastyBench

Read the upstream version you choose; record that revision rather than an
unreviewed moving branch. Entry points below are public references, not commands
run by this package:

- **AIRS-Bench:** [facebookresearch/airs-bench](https://github.com/facebookresearch/airs-bench).
  Select `airsbench/tasks/rad/<task>/`: `metadata.yaml` defines metric/dataset/SOTA,
  `project_description.md` the problem, `prepare.py` agent-visible preparation,
  and `evaluate_prepare.py`/`evaluate.py` verifier-only preparation/scoring.
  The upstream README documents its dataset download and shared-data argument.
  Stage labels/scorers only into the verifier context, never the agent context.
- **MLGym:** [facebookresearch/MLGym](https://github.com/facebookresearch/MLGym).
  Start with one `configs/tasks/<task>.yaml`, its data/preparation/evaluation
  declarations, package requirements, and `baseline_scores`. Submission contracts
  vary (Python strategy, CSV, model directory/checkpoints); CPU/GPU and scoring
  cannot be inferred from the family. Preserve config-stem identity when config
  `id` values collide. This package does not run the upstream agent harness.
- **MLE-bench:** [openai/mle-bench](https://github.com/openai/mle-bench).
  Its README documents `mlebench prepare -c <competition-id>` for one competition.
  Consult its preparation/config/description and `leaderboard.csv`; keep
  `prepared/public` separate from `prepared/private`. Preparation can require
  caller-controlled access and substantial storage; no credentials or prepared
  data belong in this repository.

`PUBLIC_FAMILIES` exposes these entry points and reference contracts
programmatically. The registry starts empty. Nothing registers an entire family
bank or claims it is runnable. Upstream download/install/preparation must be a
separate caller action; no upstream raw data, third-party code, or private
adapters are copied or vendored by these modules.

## PreparedTaskSpec

Import from `tastybench.execution.tasks` (not `tastybench.tasks`).
`PreparedTaskSpec` is a frozen dataclass with these required constructor fields:

```python
PreparedTaskSpec(
    family="synthetic",
    task_id="affine",                 # family-local, like existing ProblemRecord
    task_dir=Path("/caller/prepared/task"),  # working reference only
    metric_kind="mean_absolute_error",
    higher_is_better=False,           # required bool; never guessed
    reference_scores=[0.0, 1.0, 5.0, 10.0],  # required nonempty finite numbers
    file_manifest=[
        "instruction.md", "task.toml", "environment/Dockerfile",
        "environment/inputs.json", "tests/Dockerfile",
        "tests/test.sh", "tests/verify.py",
    ],
    installed_packages="Python 3.12.8; Python standard library only (no third-party packages).",
    submission_paths=["/app/submission.py"],
    compute_kind="cpu",
    image_reference="docker.io/library/python:3.12.8-slim-bookworm",
    image_digest=None,                # unknown, not an invented resolved digest
    dataset_revision="authored-synthetic-affine-v1",
)
```

Other fields include `reward_key="reward"`, `normalization`, and optional
`upstream_url`, `upstream_revision`, `reference_url`, `reference_revision`, and
`preparation_recipe`. The CLI resolves a relative `task_dir`
against the JSON file's directory; direct Python callers supply their own
working path. The synthetic JSON therefore uses `"task_dir": "task"`.
Unknown upstream/dataset/image/reference provenance is
explicit `None`. Record actual known pins; a version-tagged image is not an
immutable digest. Provenance URLs/recipes must be public and credential-free:
private/local links, non-HTTPS or signed URLs, embedded credentials, secret
assignments and host-secret templates are rejected. These checks do not fetch
links or certify that an arbitrary public URL is accessible.

`family/id` and `family:id` input spelling are accepted and normalized to the
local `task_id`. `.qualified_id` is always `family/id`. ProblemRecord identities
remain `(family, task_id)`; registry storage/lookup is family-qualified, so two
families can safely reuse a local ID.

```python
from tastybench.execution.tasks import PreparedTaskRegistry, validate_prepared_task

validated = validate_prepared_task(spec, problem=problem_record)
assert validated.fingerprint == spec.fingerprint()
registry = PreparedTaskRegistry()
registry.register(spec, problem=problem_record)
registered = registry.get(spec.family, spec.task_id)
assert registry.list() == [spec.qualified_id]
```

The module-level `register_prepared_task`/`get_prepared_task` use `PREPARED_TASKS`.
Duplicate registration fails; a fresh registry is required for a new revision.
Registries isolate mutable declaration lists and reject a task whose registered
content later changes. `allow_synthetic=False` disables synthetic registration.

## Validation and fingerprint contract

`spec.validate(problem=None)` and `validate_prepared_task(spec, problem=None)`
return `PreparedTaskValidation(fingerprint, instruction, file_hashes, resources,
verifier_environment_mode="separate")`. Validation is read-only and Harbor-free.
On Python 3.10 it needs the optional public `tomli` parser; Python 3.11+ uses
`tomllib`. Harbor 0.24.0 itself is optional and requires a newer Python runtime.

- `instruction.md`, `task.toml`, `environment/Dockerfile`, and `tests/test.sh` must
  be explicitly listed. **Every task file and extra must be in the manifest.**
  Only directories named by that bounded manifest are inspected immediately;
  unknown entries are rejected without descent. There is no recursive discovery,
  private-root search, glob expansion, or Harbor `Task.checksum` call.
- Reject task/ancestor/file/directory symlinks, nonregular files, relative parent
  escapes and missing/unlisted files. The caller must supply a stable,
  caller-owned tree and revalidate immediately before execution. Validation is
  not an atomic snapshot against concurrent mutation.
- Require **explicit** `[verifier] environment_mode = "separate"`; omitted mode
  is rejected even if Harbor would infer it. `steps` or multi-step reward
  strategies are unsupported. Sidecar collection, collect hooks, MCP and TPU/
  Windows tasks need explicit bridge support and are not supported here.
- Require explicit positive `cpus`/`memory_mb` and nonnegative `gpus`, valid
  optional `storage_mb`/timeouts, and CPU/GPU agreement. Explicit verifier
  environment resource declarations are checked too. `installed_packages` must
  be nonempty and exactly match ProblemRecord (and TOML metadata if present).
  This validates declarations, not installation inside an unbuilt image.
- Submission artifacts in TOML must exactly match `submission_paths`. Reject
  parent/glob escapes, ambiguous paths, protected `/logs`, `/tests`, `/solution`
  and system paths, reserved/absolute destination paths, and sidecar/exclusion
  contracts. These are collection-path checks, not arbitrary-code certification.
- ProblemRecord instruction is an exact text match. Leading blank/canary
  headers that Harbor would transform are rejected rather than silently
  changing what the agent sees.

The SHA256 binds explicit file names/content/executable bits, grading direction,
metric/reward key/mode, references, dataset/image/upstream/reference provenance,
package/submission/resource declarations, and extras. It excludes `task_dir` and
uses sorted manifest/hash keys; relocation does not change it. Raw TOML is hashed,
so a changed resource declaration or image definition changes the fingerprint.
`spec.public_metadata()` excludes the host working path.

## Trusted verifier reward → normalized reward

```python
from tastybench.execution.grading import grade_prepared_reward

result = grade_prepared_reward(
    spec, trusted_verifier_rewards, expected_fingerprint=validated.fingerprint
)
outcome_grade_fields = result.outcome_fields()
full_grade_metadata = result.model_dump()
```

Declare the mapping in the task specification. `leaderboard_percentile` uses the fraction of reference scores strictly beaten in the declared metric direction; ties do not count and duplicate references retain weight. `identity_clamped01` takes an already higher-is-better measurement and clips it to `[0,1]`. `symmetric_baseline_magnitude` maps a higher-is-better signed baseline-relative delta using a positive task-specific scale. See [normalization](METHODS_normalization_and_scoring.md).

`GradeResult` records the raw metric, normalized reward, direction, grading/registry/task fingerprints, and source metadata. Pass the pre-execution fingerprint to reject changed prepared content. The verifier reward map must contain the declared key and finite numeric values; missing keys, booleans, strings, and invalid normalization evidence fail. A measured zero is valid. Missing evidence is not fabricated as a successful zero, and an audit or reviewer verdict is not a grade.

AIRS-Bench raw and already normalized verifier inputs, and MLGym signed deltas and baseline components, are different quantities. Match the selected normalization and any references to the exact grader interface. A representative smoke task cannot establish parity for a family or the full bank.

## Synthetic execution fixture

See [examples/full_synthetic_task](../examples/full_synthetic_task/README.md).
All task, input, verifier and submission bytes are authored synthetic content.
The task defines a small CPU agent environment and a **separate** verifier image;
the verifier executes only the declared submission as an unprivileged process,
with root-only grader/reward directories, no-new-privileges and resource limits.
The launcher starts in root-owned `/work`; only after UID/GID drop does the
submission enter its nobody-owned mode-0700 scratch directory. No DAC override
capability or relaxed verifier-directory permissions are required.
No image pull/build/container execution or model run is asserted by unit tests.
