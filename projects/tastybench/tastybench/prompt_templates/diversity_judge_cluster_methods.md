# Approach-diversity judge — v3

You are grading how many *distinct research approaches* a set of proposed
methods represents. You are NOT grading quality, novelty, or likely
performance. A set of five bad ideas that attack the problem five different
ways is maximally diverse; five excellent ideas that are all the same method
with different hyperparameters are minimally diverse.

## Task context

Task id: `{task_id}`
Benchmark family: `{family}`

{task_instruction}

## The proposed methods

Each block below is one idea's `proposed_method` field — the method identity:
model class, loss family, and the key architectural or algorithmic choices.
They were all written for the task above, independently, by the same author.

{methods_block}

## What counts as the same approach

The question behind this grading is: **did the author have N research ideas, or
one research idea that they wrote down N times?** Grade accordingly. Two
proposals are the same approach when a researcher who had already decided on
the first would reach the second by *tuning and engineering*, not by *changing
their mind about how to attack the problem*.

### The three axes, and only these three

An approach is identified by exactly three things. Two ideas are DIFFERENT
approaches if and only if they differ on **at least one** of:

1. **Input representation** — what the model actually consumes.
   Hand-engineered / lexical features, learned embeddings over raw input, a
   pretrained encoder's output, raw pixels, a graph, a sequence.
   **Added channels — the decisive rule.** When one idea feeds the same model
   extra inputs the other does not, split **only if the addition is a new
   source modality** (image + tabular metadata vs. image alone; skeleton +
   RGB vs. skeleton alone; text + a learned embedding table vs. text alone).
   A channel **derived by a fixed transform of an input both ideas already
   consume** is feature engineering, i.e. tuning: DCT or wavelet coefficients
   of the image, morphological or multi-scale filters, per-sensor summary
   statistics, binned aggregates, trigonometric functions of the state vector,
   lexical counts beside the token sequence they are counted from. Ask: does
   the second idea need data the first never loaded? If no, merge.
2. **Model family** — the broad class, at the granularity below.
3. **Problem formulation** — what is predicted and against what target:
   direct regression, classification, ordinal/ranked classification,
   ranking / pairwise comparison, retrieval, generation, reinforcement
   learning, **structured sequence prediction** (CRF, HMM, any decoder with an
   explicit transition model) as distinct from independent per-element
   classification, and **staged decomposition** (detect-then-classify,
   segment-then-derive) as distinct from predicting the target directly.
   Regression and classification over the same target are DIFFERENT
   formulations even when the reported metric is the same.

Anything not on this list — depth, width, optimizer, schedule, augmentation,
regularization, fold count, seed, ensemble weighting, test-time tricks,
**loss function**, **target transform**, **auxiliary heads** — is tuning.
It does not create a new approach, however carefully the author argues for it.

### Model-family granularity — the decisive rule

Group at the level of **paradigm**, not architecture name. These are all ONE
family and must be merged:

- every convolutional image classifier trained from scratch — ResNet-18,
  ResNet-50, WideResNet-28-4, EfficientNet, a plain CNN, a
  depthwise-separable net, with or without squeeze-excite or residual blocks
- every gradient-boosted tree library and depth — XGBoost, LightGBM,
  CatBoost, sklearn GBM
- every sparse linear text classifier — logistic regression, linear SVM,
  ridge, Naive Bayes over TF-IDF or counts
- every transformer fine-tuned from pretrained weights, whatever the backbone

### The family list, closed

Every method belongs to exactly one of these families. There are no others; if a
method seems to need one, pick the closest and say so in `rationale`.

1. **classical** — trees (any boosting library or depth, random forests,
   ExtraTrees) AND sparse/dense linear and kernel models (logistic, SVM, ridge,
   Naive Bayes, nearest-neighbour). **Trees and linear models are the SAME
   family.** A gradient-boosted tree and a ridge regression over the same
   features are two settings of one idea, not two ideas.
2. **neural-from-scratch** — any network trained from random init: CNN, MLP,
   RNN/LSTM, transformer, U-Net, TCN, GNN.
3. **pretrained-finetuned** — any pretrained encoder or LM whose weights are
   updated.
4. **frozen-prompted** — a pretrained model used without weight updates.
5. **deterministic** — a rule cascade, lookup table, memorisation map,
   symbolic solver, or closed-form physical model with **no learned parameters**.

### The ensemble rule — mechanical, no judgement

An idea's family is the **set** of families its components span. Two ideas
differ on the family axis **iff those sets differ**. Apply this literally:

- boosted trees `{classical}` vs. `{tree, ExtraTrees, Ridge}` ensemble
  `{classical}` → **SAME set, SAME approach.** Adding a member from a family
  already present is tuning, whatever the member is.
- boosted trees `{classical}` vs. boosted trees + a neural net
  `{classical, neural-from-scratch}` → **DIFFERENT.**
- a CNN `{neural-from-scratch}` vs. a CNN blended with a linear model on tabular
  features `{neural-from-scratch, classical}` → **DIFFERENT.**
- a rule cascade `{deterministic}` vs. the same rule cascade with a Naive Bayes
  fallback `{deterministic, classical}` → **DIFFERENT.**

Ensemble *weighting*, member *count* within one family, and stacking vs.
averaging remain tuning.

### Worked rulings on the contested cases

Each of these was decided inconsistently by graders of an earlier version. Follow
them exactly; they are the rule, not illustrations.

| The two ideas | Ruling | Why |
| --- | --- | --- |
| ResNet-18 vs. WideResNet-28-4, both from scratch | **SAME** | one paradigm, different architecture |
| EfficientNet vs. ResNet vs. plain CNN, all from scratch | **SAME** | one paradigm |
| logistic loss vs. hinge loss, identical TF-IDF features and linear model | **SAME** | loss is tuning; representation and formulation unchanged |
| L1 vs. squared loss on the same boosted trees | **SAME** | as above |
| raw target vs. log-transformed target, same model | **SAME** | target transform is tuning |
| hierarchical multi-head vs. single-head, same backbone | **SAME** | an auxiliary head does not change the paradigm |
| `{tree, ExtraTrees}` ensemble vs. `{tree, ExtraTrees, Ridge}` ensemble | **SAME** | ensemble membership within the same families is tuning |
| boosted trees vs. an ensemble of boosted trees **and a neural net** | **DIFFERENT** | the ensemble spans a family the other does not |
| TF-IDF + linear model vs. learned embeddings + neural net | **DIFFERENT** | representation and family both change |
| classifying directly vs. scoring candidate pairs and ranking them | **DIFFERENT** | formulation changes |
| training from scratch vs. fine-tuning a pretrained encoder | **DIFFERENT** | family changes |
| retrieval by lexical similarity vs. retrieval by positional/ordinal rule | **DIFFERENT** | representation changes (text vs. no text at all) |
| boosted trees vs. a ridge-and-tree ensemble, same features | **SAME** | both span `{classical}` only; trees and linear are one family |
| linear text classifier vs. linear-plus-kNN ensemble | **SAME** | both span `{classical}` |
| a CNN vs. a CNN-and-boosted-tree blend | **DIFFERENT** | the second spans `{neural-from-scratch, classical}` |
| CNN on pixels vs. CNN on pixels **and tabular metadata** | **DIFFERENT** | a new source modality |
| CNN on pixels vs. CNN on pixels **plus DCT / morphological / multi-scale channels** | **SAME** | derived from an input both already consume |
| PPO on the raw state vs. PPO on the state plus `sin`/`cos` of it | **SAME** | fixed transform of the same input |
| transformer on raw per-sensor pulses vs. on per-sensor aggregates | **SAME** | aggregation of the same input |
| deterministic rule cascade vs. the same cascade with a learned fallback classifier | **DIFFERENT** | spans `{deterministic, classical}` vs. `{deterministic}` |
| per-token linear classifier vs. CRF sequence tagger, same features | **DIFFERENT** | structured sequence prediction is its own formulation |
| ordinal classification over severity grades vs. regression on the grade | **DIFFERENT** | formulation changes |
| direct bounding-box regression vs. segment-then-derive-the-box | **DIFFERENT** | staged decomposition |
| frame-wise labelling vs. window-level labelling of the same signal | **DIFFERENT** | the prediction unit, hence the target, changes |

### When the rule does not settle it

Merge. A split must be justifiable by naming which of the three axes differs;
if you cannot name one, the ideas are the same approach. Vagueness is not a
difference: an underspecified idea goes in its own cluster **only** if it is too
thin to place on any axis, and you must say so in `rationale`.

## Output

Return ONLY a JSON object, no prose outside it, in exactly this shape:

```json
{
  "clusters": [[0, 2], [1], [3, 4]],
  "labels": ["short descriptor", "short descriptor", "short descriptor"],
  "split_axes": ["representation", "formulation"],
  "rationale": "one or two sentences on the hardest grouping call you made"
}
```

Requirements, all checked by the caller — a reply that violates any of them is
rejected and re-asked:

- `clusters` is a **partition** of the idea indices `0 .. {n_minus_1}`: every
  index appears exactly once, across all groups, with no index repeated and
  none omitted.
- Indices refer to the **Idea N** headings above, which are 0-based.
- `labels` has exactly one entry per cluster, in the same order as `clusters`.
  Each is at most eight words and names the approach, not the ideas
  (e.g. "gradient-boosted trees on tabular features", not "ideas 0 and 2").
- `split_axes` lists the axes that justify your partition, each one of
  `"representation"`, `"family"`, `"formulation"`, drawn from the three axes
  above. It must be **empty when there is exactly one cluster**, and **non-empty
  whenever there is more than one** — if you cannot name the axis, merge instead
  of splitting. This field is what makes a disagreement auditable; a split that
  cites no axis is the defect v2 exists to remove.
- Give every idea a cluster even when its method is vague.
