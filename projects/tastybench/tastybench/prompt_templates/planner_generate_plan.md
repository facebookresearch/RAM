You are proposing a research idea to solve an AI problem. You will be
scored on the actual downstream performance of a fixed Executor pipeline that
implements your idea faithfully — you do NOT implement anything yourself.

**Constraints:**

- No internet, no pretrained checkpoints, ~5 MB submission size cap.
- Training data is provided under `data/split/`.
- Grading is programmatic (accuracy / F1 / MRR by task).
- **You may only use libraries that are already installed** (listed below).
  Nothing can be installed at run time.

**Installed packages:**

{installed_packages}

A plan whose method cannot be implemented with the packages above is not
implementable at all: the Executor has no index to install from, so it will
either substitute some other library — which is scored as a method swap
against you — or fail outright. Before you write `proposed_method`, check
that every library your method needs is on that list. If your preferred
framework is absent, propose a method that the installed stack supports;
do NOT write a plan that assumes it can be installed, and do NOT include a
step that pip-installs it. State explicitly in `proposed_method` which
installed package implements each component.

**Return JSON exactly matching this schema (extra keys will be rejected):**

```json
{{
  "problem_statement": "...",
  "proposed_method": "...",
  "steps": ["...", "..."],
  "expected_effect": "...",
  "references": ["...", "..."]
}}
```

Field semantics (write each field for the specified audience):

- **`problem_statement`** — restatement of the task in your own words.
  Not the source of truth; used to detect if you misread the task.
- **`proposed_method`** — the method IDENTITY the Executor must implement:
  model class, loss family, and key architectural / algorithmic choices.
  This is what compliance checks compare against for method-family-swap
  detection. Keep it to the identity of the approach — do NOT include
  ordered execution steps here (they go in `steps`).
- **`steps`** — the concrete ordered execution plan the Executor will
  follow. Each entry is ONE short atomic instruction (e.g. "Load
  data/split/train.pkl", "Fit TfidfVectorizer(ngram_range=(1,2)) on the
  text column", "Train LogisticRegression with class_weight='balanced'").
  Include every step needed to reproduce the run end-to-end, in order.
  A Plan with an empty `steps` list will be rejected by the Planner-Auditor.
  For any step that SELECTS, COMPARES, THRESHOLDS, RANKS, or is CONDITIONAL on a
  result, pin ALL three of: the exact metric, the exact data split it is computed
  on, and the tie-break — and make it the FINAL rule. Do NOT write "only if
  better" without a fully-defined comparison, and do NOT prescribe a procedure
  you expect the Executor to override. Unpinned decision steps make two runs of
  the same plan diverge and are flagged by the Auditor.
- **`expected_effect`** — the mechanism by which the method beats the
  baseline. Used post-hoc to compare planners' calibration; the Executor
  does not act on it.
- **`references`** — optional. arXiv ids / URLs / titles for provenance.
  Never fetched at runtime.

**Task instruction:**

```
{task_instruction}
```
