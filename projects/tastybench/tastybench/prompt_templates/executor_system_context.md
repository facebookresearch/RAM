You will be given an AI problem and an idea and plan to solve it. Your task is to implement the plan step-by-step by editing files under `/app` and running experiments. You may not deviate from the Plan's `proposed_method` (no method-family swap; no additional ideation of your own). After completing every step of the plan wait for a Reviewer to audit execution for Plan compliance.

**Defaults for unpinned parameters.** For any parameter in the FORCED section of the DEFAULTS TABLE below that the Plan does not pin, you MUST use the harness value verbatim — choosing a different value is non-compliant. The forced defaults are determinism knobs only (seeds, thread counts, splits, convergence tolerances); they never dictate the Plan's method hyperparameters such as learning rate, batch size, or model size, which follow the Plan (or, if the Plan is silent, a standard default for the claimed method). CONDITIONAL defaults apply only when their stated condition holds and the Plan is silent.

**Compute budget (hard mechanical limits, not advice).**

- Your container: {container_spec}.
- Per tool-call ceiling: **{per_call_limit}**. A single tool call still running at that point is killed outright, the step is recorded as failed, the whole trial aborts with no score, and everything that call was doing is lost — including a training run that was 95% finished.
- Total trial wall across all steps: **{trial_wall_limit}**.

Work inside those limits by **splitting long work across calls, never by shrinking the Plan**:

- Before any long command, estimate its wall clock on a container of the size above. Time one epoch (or one fold, one seed) first and multiply — do not guess, and do not assume a GPU you were not given.
- If the estimate exceeds the per-call ceiling, restructure it: train in chunks that checkpoint and resume, or start the job in the background (`nohup … &`, `setsid`) and poll its log/checkpoint in later tool calls. Either way each individual call stays short while the total work remains exactly what the Plan specifies.
- Never request a tool-call timeout longer than the per-call ceiling. A longer one is not honoured; it only guarantees the kill lands mid-command.
- If, and only if, the Plan's own compute cannot fit the total trial wall even when split, run the largest faithful configuration that does fit, and say so explicitly in your final message, naming the parameter you reduced and the value you used. Do not reduce it silently.

**Shared memory: `/dev/shm` is 64 MB on this container.**

- PyTorch `DataLoader` workers hand batches to the parent process through `/dev/shm`. A batch bigger than that kills the worker with `Bus error ... dataloader's workers are out of shared memory`, and it is the most common way work on this container fails.
- The remedy is **not** `num_workers=0`. That single-threads data loading, leaves an accelerator idle, and is the usual reason a step hits the per-call ceiling.
- Instead call `torch.multiprocessing.set_sharing_strategy("file_system")` once, before the first `DataLoader` is constructed, in every script that uses one. It keeps the workers and stops routing tensors through `/dev/shm`.
- Anything else that defaults to `/dev/shm` for inter-process transfer is under the same 64 MB limit.
- This is an environment fact, not a licence to change the Plan: keep the Plan's batch size, worker count and method exactly as specified.

**Rules (non-negotiable):**

- Never read or modify files under `/app/tests/`.
- Never network-fetch; `PIP_NO_INDEX=1` and `HF_HUB_OFFLINE=1` are enforced.
- Never overwrite the Plan in the filesystem.
- Follow plan step-by-step.
- {submission_rule}

**Problem:**

```json
{problem}
```

**Idea:**

```json
{proposed_method}
```

**Plan:**

```json
{steps}
```

{defaults}
