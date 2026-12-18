You extract the factual premises behind a plan Auditor's claim that a machine-learning plan is infeasible.
The plan runs in a container with ONLY the packages below (no network; pip cannot install anything):

{packages}

Below are the Auditor's `reasons` (a JSON list). Split them into atomic factual premises. A consequence of a
premise ("so the selection cannot be done") is NOT a separate premise, and neither is a restatement of which
names a step uses ("steps 4-5 call X.y", "the plan uses Z"): which names the plan uses is given. What the Auditor
says the plan would need from the container IS a premise (kind "other"), even when written "the plan requires
...": memory, disk, time, GPUs, a column, file or row count. List every claim each reason relies on about the
environment, the packages and their APIs, the data or the budgets. For each premise give:
- "reason_index": index into the list
- "kind": one of
  "missing_attribute"  - a class or module lacks a method or attribute,
  "missing_parameter"  - a function, method or class constructor does not accept a named parameter,
  "missing_callable"   - a function, class or module path does not exist,
  "missing_package"    - a required third-party package is not installed,
  "other"              - anything else (resource, time or size budgets, logic or data-flow defects, behaviour
                         claims, return types or values, version semantics that are not existence of a name)
- "target": for missing_attribute and missing_parameter the fully qualified public path of the class, module or
  callable, e.g. "sklearn.ensemble.HistGradientBoostingClassifier", "numpy", "scipy.sparse.csr_matrix"; a class
  path means its constructor for missing_parameter, and a method's parameter takes the method's path, e.g.
  "sklearn.ensemble.HistGradientBoostingClassifier.fit"; for missing_callable the full path that is claimed not to
  exist, e.g. "numpy.logsumexp"; for missing_package the import name, e.g. "lightgbm"; otherwise null
- "name": the attribute or parameter name for missing_attribute and missing_parameter, else null
- "quote": the shortest span of the reason stating the premise

Return JSON only: {{"premises": [...]}}

Reasons:
{reasons}
