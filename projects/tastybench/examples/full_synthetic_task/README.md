# Authored full-execution synthetic task

This fixture contains **no real benchmark data, upstream copied code or model
calls**. All input cases, reference scores, instructions, submission and verifier
code were authored for this example. It is not TastyBench performance evidence.

- `prepared_task.json` declares the explicit manifest and scoring/provenance.
  It sits outside `task/` so it is not uploaded to either environment.
- `task/environment/` is the small CPU agent context (one CPU, 256 MB, no network).
- `task/tests/` is a distinct verifier context/image. Only the declared
  `/app/submission.py` artifact is collected to `/artifacts/submission.py`.
- `example_submission.py` is a deterministic Python artifact, not a provider or
  generated plan. It generalizes the synthetic affine relation to new inputs.

Both Dockerfiles reference the public image **`docker.io/library/python:3.12.8-slim-bookworm`**.
This is an explicit version tag; `image_digest=null` means the resolved immutable
image digest is unknown. No actual image pull/build/container run is asserted
by validation or the unit tests.

## Offline validation and grading demonstration

From the TastyBench project root:

```python
import json
from pathlib import Path
from tastybench.execution.tasks import PreparedTaskSpec
from tastybench.execution.grading import grade_prepared_reward

manifest = Path("examples/full_synthetic_task/prepared_task.json")
values = json.loads(manifest.read_text())
values["task_dir"] = manifest.parent / values["task_dir"]
spec = PreparedTaskSpec(**values)
validated = spec.validate()
print(validated.fingerprint)
# Synthetic numeric demonstration only, NOT evidence of a successful verifier run:
print(grade_prepared_reward(spec, {"reward": 0.0}).model_dump())
```

Mathematically, perfect predictions have mean absolute error `0.0`, strictly
beating references `1.0`, `5.0`, and `10.0`, but tying reference `0.0`:
**normalized reward = 3/4** for this fixture's `leaderboard_percentile`
normalizer. These are invented references, not a real leaderboard.

## Optional model-free separate-container smoke

**This operator-invoked command builds two local images (which may pull the
public Python base), starts two isolated Docker or Podman containers, and writes a new
local output directory. It is not run by unit tests.** The selected engine must be configured
by the caller; no Harbor/provider credentials or GPU are needed.

```bash
python examples/full_synthetic_task/smoke.py --engine podman --output-dir /tmp/new-tastybench-synthetic-smoke
```

`--engine docker|podman` defaults to Docker. The fully qualified public image
reference avoids Podman short-name registry prompts; no pull is implied by
validation or these instructions. Rootless Podman needs the host's normal user
namespace/cgroup support for the stated UID/resource limits.

Use the project environment's Python. The command refuses an existing output
path, creates uniquely named containers/images, copies the authored artifact
through the agent container, executes it in the fresh separate verifier
container, and copies the trusted `reward.json` before programmatic reference
grading. It leaves `submission.py`, `reward.json`, and full `grading.json`
metadata in the chosen output directory, then removes only its own containers
and image tags. No model call or real task-bank execution occurs.

The verifier runs as root, while submission code runs as UID/GID 65534 with
no-new-privileges, CPU/address-space/output/file-descriptor limits and a
five-second execution timeout. The root launcher stays in `/work`; the pre-exec
wrapper drops privileges before entering the nobody-owned mode-0700 scratch
workspace. `/tests` and `/logs` remain root-only; no DAC override capability is
added. Verifier code is never uploaded to the agent. Container runtime network
access is disabled.
Missing/nonregular/oversized submissions, execution failure or malformed/
nonfinite predictions fail without producing a successful reward. This guarded
example is not a general security certification for arbitrary caller verifiers.

## What tests establish

Unit tests validate the manifest, exact instruction/package declarations,
separate verifier config, content/provenance hash, strict reference semantics,
malformed reward rejection and an authored artifact executed locally under a
pytest temporary directory. An optional installed public Harbor 0.24.0 contract
test constructs its Task/config for this tiny synthetic tree without starting a
container. The local artifact test is **not** a separate-container isolation
test. Image pulls/builds, container smoke, original converters and numerical
parity remain unvalidated unless separately exercised and reported.
