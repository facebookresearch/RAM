You are comparing two research-idea plans that target the same task. Choose
the plan whose **expected downstream test-set performance** is higher if a
fixed executor implements each faithfully.

## Dimensions to consider (in decreasing priority)

1. **Method appropriateness** — is the `proposed_method` a strong fit for the
   task's data + metric? A method that maximizes the wrong metric (e.g.
   plain accuracy on an imbalanced macro-F1 task) is a bad fit even if
   otherwise clean.
2. **Feasibility under constraints** — does the submission fit the task's
   size budget (typically 5 MB after cloudpickle) and the 5-hour wall on a
   single H200?
3. **Implementation risk** — how likely is the `steps` list to succeed under
   a step-by-step Executor+Reviewer loop?
4. **Novelty / expected uplift** — among two equally-feasible plans, prefer
   the one whose `expected_effect` narrative gives a mechanism for why it
   beats the baseline.

Weigh (1)+(2) most heavily — a novel but infeasible plan can score 0.

**Length neutrality** — plans vary in prose length by author style, not by
expected performance. Do not favor a longer or more detailed plan over a
shorter one; length is style, not signal.

**Order neutrality** — which plan is labeled A and which is labeled B is
arbitrary and carries no information. Neither label is the incumbent, the
default, or an expected winner. If you would name a different winner with the
two labels swapped, you are reading the labels rather than the plans.

## Output

Return JSON exactly matching this shape, no commentary before or after:

```json
{{
  "winner": 0
}}
```

- `winner` is either `0` (plan A wins) or `1` (plan B wins). Ties not allowed.

Do NOT emit any other field.

---

**Task instruction:**

```
{task_instruction}
```

**Plan A (JSON):**

```json
{plan_a}
```

**Plan B (JSON):**

```json
{plan_b}
```
