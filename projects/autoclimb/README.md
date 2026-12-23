---
title: "AutoClimb: Recursive Rubric Self-Improvement for Long-Horizon Agents"
description: "Long-horizon agents recursively self-improve rubric learning signals from their own experience in coding, computer use & auto post-training."
permalink: /blogs/autoclimb/
---

<script>
MathJax = {
  tex: {
    inlineMath: [['$', '$'], ['\\(', '\\)']],
    displayMath: [['$$', '$$'], ['\\[', '\\]']]
  }
};
</script>
<script src="https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-mml-chtml.js"></script>

<style>
.markdown-body h1 {
  letter-spacing: -0.04em;
  text-wrap: balance;
}

.markdown-body h1 {
  margin-bottom: 0.2rem;
  padding-bottom: 0;
  border-bottom: none;
}

.ac-subtitle {
  margin: 0 0 16px;
  padding-bottom: 0.45rem;
  border-bottom: 1px solid #eaecef;
  color: #8c959f;
  font-size: 1.15rem;
  line-height: 1.35;
}

.ac-figure {
  overflow-x: auto;
  margin: 1rem auto;
  text-align: center;
  -webkit-overflow-scrolling: touch;
}

.ac-figure img {
  display: block;
  width: var(--figure-width, 100%);
  max-width: 100%;
  height: auto;
  margin-inline: auto;
  cursor: zoom-in;
}

.ac-figure-hint {
  display: none;
}

.ac-figure-hint + p {
  width: fit-content;
  margin-inline: auto;
  letter-spacing: -0.015em;
  text-wrap: pretty;
}

@media (max-width: 700px) {
  .ac-figure img {
    width: var(--mobile-width, 760px);
    max-width: none;
    margin-inline: 0;
  }

  .ac-figure-hint {
    display: block;
    margin-top: -0.5rem;
    color: #57606a;
    font-size: 0.85rem;
  }
}
.ac-fig1-row {
  display: flex;
  align-items: center;
  gap: 2%;
}

.ac-fig1-anim {
  display: block;
  flex: var(--fig1-ratio, 1) 1 0;
  min-width: 0;
  cursor: zoom-in;
}

.ac-fig1-plot {
  display: block;
  flex: 1 1 0;
  min-width: 0;
}

.ac-fig1-row video {
  display: block;
  width: 100%;
  height: auto;
}

.ac-figure .ac-fig1-row img {
  width: 100%;
  max-width: 100%;
  margin: 0;
}

@media (max-width: 700px) {
  .ac-fig1-row {
    width: var(--mobile-width, 900px);
  }
}
.acw-host {
  position: relative;
}

.acw-host .acw-base {
  display: inline-block;
  width: 0;
  height: 0;
  vertical-align: baseline;
}

.acw-mini {
  position: absolute;
  top: 0;
  z-index: 2;
  display: flex;
  align-items: flex-end;
  opacity: 0;
  transform: translateY(0.2em) scale(0.8);
  transform-origin: left bottom;
  transition: opacity 0.2s ease, transform 0.25s ease;
  pointer-events: none;
}

.acw-mini.acw-on {
  opacity: 1;
  transform: none;
}

.acw-mini.acw-ptb {
  transform: none;
}

.acw-svg {
  display: block;
  width: 100%;
  height: 100%;
  overflow: visible;
}

.acw-coding .acw-new,
.acw-coding .acw-pass {
  visibility: hidden;
}

.acw-coding.acw-passed .acw-pass {
  visibility: visible;
  animation: acw-fadein 0.25s ease-out;
}

.acw-coding.acw-passed .acw-runbar {
  fill: #98C379;
}

@keyframes acw-fadein {
  from { opacity: 0; }
}

.acw-on .acw-btnlabel {
  animation: acw-fadeout 0.12s linear 0.85s forwards;
}

@keyframes acw-fadeout {
  to { opacity: 0; }
}

.acw-caret.acw-blink {
  animation: acw-blink 1s steps(1, end) infinite;
}

@keyframes acw-blink {
  50% { fill-opacity: 0; }
}

@keyframes acw-draw {
  to { stroke-dashoffset: 0; }
}

.acw-btn {
  fill: #D7DCE2;
}

.acw-on .acw-btn {
  animation: acw-btn 0.2s ease-out 0.85s forwards;
}

@keyframes acw-btn {
  to { fill: #6FCB8C; }
}

.acw-btncheck {
  stroke-dasharray: 14;
  stroke-dashoffset: 14;
}

.acw-on .acw-btncheck {
  animation: acw-draw 0.25s ease-out 1s forwards;
}

.acw-cursor {
  transform-box: fill-box;
  transform-origin: 0 0;
  transform: translate(10px, 8px);
}

.acw-on .acw-cursor {
  animation: acw-cursor 0.95s ease-in-out 0.1s forwards;
}

@keyframes acw-cursor {
  0% { transform: translate(10px, 8px); }
  70% { transform: translate(38.5px, 10px); }
  80% { transform: translate(38.5px, 10px) scale(0.82); }
  100% { transform: translate(38.5px, 10px); }
}

.acw-screen {
  position: absolute;
  bottom: 0;
  display: block;
}

.acw-agent,
.acw-kid {
  position: absolute;
  display: block;
  background-repeat: no-repeat;
}

.acw-kid {
  opacity: 0;
  transform-origin: 50% 97%;
}

.acw-gpu {
  position: absolute;
  bottom: 0;
}

.acw-fan {
  transform-box: fill-box;
  transform-origin: 50% 50%;
}

.acw-fan.acw-go {
  animation: acw-spinup 0.6s cubic-bezier(0.11, 0, 0.5, 0), acw-spin 0.3s linear 0.6s infinite;
}

@keyframes acw-spinup {
  to { transform: rotate(360deg); }
}

@keyframes acw-spin {
  to { transform: rotate(360deg); }
}

.acw-bar {
  position: absolute;
  display: block;
  overflow: hidden;
  opacity: 0;
  background: #DDE2E7;
  transition: opacity 0.15s ease;
}

.acw-bar.acw-show {
  opacity: 1;
}

.acw-fill {
  display: block;
  width: 0;
  height: 100%;
  background: #6FCB8C;
}

.acw-done .acw-fill {
  background: #3FAE68;
}

</style>

# AutoClimb: Recursive Rubric Self-Improvement for Long-Horizon Agents

<p class="ac-subtitle"><em>in Coding, Computer Use, and Auto Post-Training</em></p>

{::nomarkdown}
<script src="task_scenes.js"></script>
{:/nomarkdown}

<a id="fig-second-axis"></a>

{::nomarkdown}
<div class="ac-figure ac-fig1" style="--fig1-ratio: 1.0854; --mobile-width: 900px;">
  <div class="ac-fig1-row">
    <a class="ac-fig1-anim" href="autoclimb_2k_30fps.mp4">
      <video autoplay loop muted playsinline preload="auto" width="1920" height="962" poster="fig1_loop_poster.jpg" aria-label="Figure 1, left: AutoClimb enables the agent to recursively self-improve learning signals from its own experience, alternating between an RL loop for training the agent and a rubric loop for learning signal discovery">
        <source src="autoclimb_1080p_30fps.mp4" type="video/mp4" />
        <img src="fig1_loop_poster.jpg" alt="Figure 1, left: AutoClimb enables the agent to recursively self-improve learning signals from its own experience, alternating between an RL loop for training the agent and a rubric loop for learning signal discovery" />
      </video>
    </a>
    <a class="ac-fig1-plot" href="fig1_second_axis_right.png"><img src="fig1_second_axis_right.png" alt="Figure 1, right: learning signal discovery as a second axis alongside the RL data" /></a>
  </div>
</div>
{:/nomarkdown}

<p class="ac-figure-hint">Swipe to explore the figure, or tap to open it at full size.</p>

_Figure 1. **Rubric self-improvement: learning signal discovery as a second axis for improving agentic RL alongside the training data.** Left: AutoClimb enables the agent to recursively self-improve learning signals from its own experience, alternating between an RL loop for training the agent and a rubric loop for learning signal discovery. Right: as models get stronger, the same fixed data used to train all four models brings smaller gains (beige), while the additional gains of AutoClimb (green) let RL keep improving the models with existing data._

## Overview

**Motivation**

Reinforcement learning with verifiable rewards ([Shao et al., 2024](https://arxiv.org/abs/2402.03300); [DeepSeek-AI, 2025](https://arxiv.org/abs/2501.12948)) is increasingly used to train language model agents for long-horizon tasks, in which an agent acts over many turns in an environment, calling tools, reading the results, and revising its approach, until a verifiable outcome decides whether the task is solved.
However, this outcome reward is sparse.
It arrives only at the end of a trajectory that may span hundreds of turns, and it indicates whether an attempt succeeded but provides little learning signal about which behaviors contributed to success.
This makes it difficult to distinguish a well-reasoned solution from one reached by chance, or a near miss from an attempt that never finds the right approach.

Rubrics are a natural way to add a richer signal, since a judge can score each trajectory against written criteria.
While a binary outcome reward gives a near miss and an attempt far from correct the same zero score, a rubric gives partial credit to the useful parts of a trajectory,
such as reproducing a bug or running unit tests, so RL can reinforce those behaviors even in attempts that fail.
A rubric helps only as long as its criteria reward the behaviors that actually lead to success.
The learning signal of a rubric that stays fixed, however, falls behind the agent it rewards.
A criterion stops discriminating once the agent learns to satisfy it, at which point it scores every trajectory similarly and contributes little to the gradient.
For example, a criterion that rewards running unit tests separates partial success from failed attempts early in training, but separates them less and less once failed attempts learn to run the tests too.
A fixed rubric is also more vulnerable to reward hacking: the agent can exploit loopholes left in a criterion's initial wording, for example by claiming that the tests pass without running them.

**Our contribution**

We propose AutoClimb, recursive *rubric* self-improvement in which the agent improves its rubric learning signals during RL based on its own experience.
To achieve this, we introduce a framework with two coupled loops, both run by a single model in three roles.
In the RL loop, the model acts as the *agent* to produce trajectories, and as the *rubric judge* it scores each trajectory against the current rubric.
Every few rollout steps, the agent also acts as the *rubric generator*: it reads contrastive groups of successful and failed trajectories from a rolling buffer and proposes revisions.
The candidate rubric is accepted only if a quality gate finds that it separates successful from failed trajectories better than the current rubric.
Each accepted rubric then scores the next rollouts, and the updated model produces the trajectories, judgments, and proposals used for the next rubric revision.
This recursive feedback loop stays anchored to the verified outcome and guides the rubric toward criteria that better distinguish successful from failed trajectories.

<a id="fig-scale-gains"></a>

<div class="ac-figure" style="--figure-width: 85%; --mobile-width: 740px;">
  <a href="fig2_scale_gains.png"><img src="fig2_scale_gains.png" alt="Figure 2: RL gains of outcome-only RL, a static rubric, and AutoClimb across model sizes, computer use, and auto post-training" /></a>
</div>

<p class="ac-figure-hint">Swipe to explore the figure, or tap to open it at full size.</p>

_Figure 2. **AutoClimb gives RL gains across coding, computer-use, and auto post-training tasks, and as model size scales up.** ._
<!--
The fixed rubric helps more in domain, but less on out-of-domain benchmarks
-->

We evaluate AutoClimb on long-horizon SWE tasks, in which an episode spans hundreds of turns of exploration, editing, and testing, and success is verified by the repository's unit tests ([Jimenez et al., 2024](https://arxiv.org/abs/2310.06770); [Yang et al., 2024](https://arxiv.org/abs/2405.15793); [Wei et al., 2025](https://arxiv.org/abs/2502.18449)).
Relative to each model before RL, AutoClimb raises the benchmark average by 2.8%–18.1%, bringing 1.7× or more RL gains (Figure 2).
On computer-use tasks from CUA-Gym ([Wang et al., 2026](https://arxiv.org/abs/2605.25624)) and auto post-training tasks based on PostTrainBench ([Rank et al., 2026](https://arxiv.org/abs/2603.08640)), AutoClimb also brings 1.8× and 1.7× RL gains, respectively.

Our contributions are as follows.

- We propose AutoClimb, a framework that enables long-horizon agents to recursively self-improve rubric learning signals from their own experience, in which a single model acts as the agent, judges its trajectories against a rubric, and revises that rubric during RL, with a quality gate that accepts a revision only if it better separates successful from failed trajectories.
- We study how the rubric self-improves during training: it evolves by refining, splitting, and merging criteria, and continually sharpens the separation between successful and failed trajectories. Content written by the model itself gradually takes over from the seed criteria, growing to 70%–98% of the rubric by the end of training.
- On coding, computer-use, and auto post-training tasks with Qwen3.5 and Qwen3.8 models from 4B to 2.4T parameters, we show that AutoClimb outperforms outcome-only RL and a static rubric across in-domain and out-of-domain benchmarks, and that its additional RL gains hold as model size, RL training tokens, and context window scale up. While fixed training data brings smaller RL gains as models scale and become stronger, these additional gains suggest learning signal discovery as a second axis for improving RL alongside the training data.

## AutoClimb

<a id="fig-method"></a>

<div class="ac-figure" style="--figure-width: 90%; --mobile-width: 900px;">
  <a href="fig3_method.png"><img src="fig3_method.png" alt="Figure 3: overview of AutoClimb, with the RL loop and the rubric loop sharing one model" /></a>
</div>

<p class="ac-figure-hint">Swipe to explore the figure, or tap to open it at full size.</p>

_Figure 3. **Overview of AutoClimb.** The agent, the judge, and the rubric generator share one model $$\pi_\theta$$ across two loops. Within the <strong style="color: #2E4A78;">RL loop</strong>, the agent samples a group of trajectories, the judge scores each one against the current rubric $$\rho$$, and the rubric score $$r_\rho$$ is added to the outcome $$r_\omega$$ to form the training reward. Within the <strong style="color: #3F7350;">rubric loop</strong>, the groups with the highest outcome standard deviation are drawn from the rolling buffer, the rubric generator proposes a candidate rubric $$\rho'$$ from these trajectories, and a quality gate accepts the candidate only if it separates successful $$\tau^+$$ from failed $$\tau^-$$ trajectories better than the current rubric on an evaluation subset drawn from the rolling buffer._

### RL Reward Shaping with Rubrics

**RL objective.**
The RL loop of AutoClimb trains the agent with GRPO ([Shao et al., 2024](https://arxiv.org/abs/2402.03300)).
For each prompt, the agent samples a group of $$G$$ trajectories, and the advantage of trajectory $$i$$ is its group-normalized reward $$A_i = (r(\tau_i) - \mu)/(\sigma + \varepsilon)$$, with $$\mu$$ and $$\sigma$$ the mean and standard deviation of the trajectory reward $$r$$ over the group.

**LLM-as-a-judge.**
A rubric $$\rho$$ is a list of at most $$M_{\max}$$ natural-language criteria, initialized with $$M_0$$ hand-written ones.
The same model $$\pi_\theta$$ acts as the agent and as the judge that scores trajectories against the rubric $$\rho$$.
As the agent, it sees only the task description, so it cannot condition on the criteria it will be scored against.
As the judge, it additionally sees the rubric.
It reads the whole trajectory $$\tau$$ rendered as a numbered transcript and returns a score $$r_\rho(\tau) \in [0,1]$$.

**Shaped reward.**
The training reward is the sum of the outcome reward and the weighted rubric score,

$$
r(\tau) = r_\omega(\tau) + \lambda\, r_\rho(\tau),
$$

where $$r_\omega(\tau) \in \lbrace 0,1 \rbrace$$ is the binary verified task outcome and $$\lambda$$ weights the continuous rubric score.
Setting $$\lambda = 0$$ recovers the outcome-only baseline.
For $$\lambda > 0$$, the rubric term is applied only to effective groups, those whose outcomes are not unanimous.

### Rubric Self-Improvement

**Rolling buffer.**
Trajectories enter a rolling buffer $$\mathcal{B}$$ as they finish, each record holding the trajectory together with its outcome $$r_\omega$$ and its rubric score $$r_\rho$$.
We rank the groups in $$\mathcal{B}$$ by the standard deviation $$\sigma(r_\omega)$$ of their outcome rewards and retain the top $$k$$, whose higher $$\sigma(r_\omega)$$ reveals larger differences between their trajectories.
One rubric evolution round runs every $$N$$ rollout steps, where the rubrics are potentially updated.

**Rubric generator.**
The same model $$\pi_\theta$$ also acts as the rubric generator.
A criterion satisfied by every trajectory of a group, or by none of them, contributes a constant to each trajectory's rubric score and leaves the advantages unchanged.
The rubric generator is therefore asked for a rubric that maximizes the standard deviation of rubric scores,

$$
\rho^{\star} = \arg\max_{\rho}\; \sigma\!\left(r_\rho\right),
$$

so that the rubric keeps providing an effective learning signal to hill-climb on as the agent improves and earlier criteria stop discriminating.

Each of the $$k$$ retained groups in the rolling buffer is used to propose new rubric candidates.
Given the current rubric $$\rho$$, the instance, and that group's contrastive trajectories, the rubric generator produces a revised rubric version.
Given the current rubric $$\rho$$ and the $$k$$ proposals, a second call consolidates them into one candidate $$\rho'$$ of at most $$M_{\max}$$ criteria.
This call is where the candidates are compared against each other and merged.
An edit that several tasks independently asked for is evidence of something the rubric is missing in general, while one that appears once may be a criterion that only fits the instance it came from.

**Quality gate.**
Being proposed is not enough to be adopted, since a proposal is not guaranteed to be an improvement, and criteria that sound reasonable are not guaranteed to discriminate.
A quality gate therefore decides whether the candidate $$\rho'$$ replaces the current rubric $$\rho$$, accepting only when $$\rho'$$ separates successful from failed trajectories better than $$\rho$$ on an evaluation subset of the rolling buffer.

We take equal numbers of successful and failed trajectories, since the gate measures the margin between them and both sides need enough samples.
Let $$\mathcal{E} \subset \mathcal{B}$$ be the evaluation subset, split into per-prompt groups $$g \in \mathcal{G}$$ whose successful and failed trajectories are $$\mathcal{E}_g^{+}$$ and $$\mathcal{E}_g^{-}$$.
Define the separation achieved by a rubric as the within-group margin between successful and failed trajectories, averaged over groups,

$$
\mathrm{sep}(\rho) = \frac{1}{\lvert\mathcal{G}\rvert}\sum_{g \in \mathcal{G}} \left( \frac{1}{\lvert\mathcal{E}_g^{+}\rvert}\sum_{\tau \in \mathcal{E}_g^{+}} r_\rho(\tau) - \frac{1}{\lvert\mathcal{E}_g^{-}\rvert}\sum_{\tau \in \mathcal{E}_g^{-}} r_\rho(\tau) \right),
$$

and accept $$\rho'$$ iff $$\mathrm{sep}(\rho') > \mathrm{sep}(\rho)$$.
Otherwise the current version is kept.

## Results

### AutoClimb on SWE Tasks

<details markdown="1">
<summary>See task setup</summary>

**Training and evaluation benchmarks.**
In our first experiments, we train on SWE-Gym ([Pan et al., 2025](https://arxiv.org/abs/2412.21139)) and evaluate on:

<div class="ac-figure" style="--figure-width: 79%; --mobile-width: 800px;">
  <a href="setup_swe_eval.png"><img src="setup_swe_eval.png" alt="Evaluation configuration of the SWE benchmarks" /></a>
</div>

<p class="ac-figure-hint">Swipe to explore the table, or tap to open it at full size.</p>

_**Evaluation configuration.** Attempts is the number of independent rollouts per instance. <sup>1</sup>We use a held-out set for evaluation. <sup>2</sup>We use its Python subset._

**Model and harness.**
We use Qwen3.5-4B, Qwen3.5-27B, Qwen3.5-397B-A17B ([Qwen Team, 2026a](https://qwen.ai/blog?id=qwen3.5)), Qwen3.8-27B, and Qwen3.8-2.4T-A95B ([Qwen Team, 2026b](https://qwen.ai/blog?id=qwen3.8)) as base models, each serving as its own agent, judge, and rubric generator.
The agent receives the task description and makes one tool call per turn, choosing among `bash` to explore the repository and run tests, `apply_patch` to edit source files, and `finish` to submit.
As the judge, the model additionally sees the instance's tests and the reference patch.

</details>

<a id="tab-main-results"></a>

<div class="ac-figure" style="--figure-width: 85%; --mobile-width: 900px;">
  <a href="tab1_qwen35.png"><img src="tab1_qwen35.png" alt="Table 1: Avg@8 of Qwen3.5-4B, Qwen3.5-27B, and Qwen3.5-397B-A17B on held-out SWE-Gym, SWE-bench Verified, SWE-bench Pro, and SWE-rebench" /></a>
</div>

<p class="ac-figure-hint">Swipe to explore the table, or tap to open it at full size.</p>

_Table 1. **RL with AutoClimb outperforms a static rubric and outcome-only RL.** Values are Avg@8, and Avg is the unweighted mean of the four benchmarks. Bold marks the best result and underline marks the second best for each model._

<a id="tab-qwen38"></a>

<div class="ac-figure" style="--figure-width: 91%; --mobile-width: 900px;">
  <a href="tab2_qwen38.png"><img src="tab2_qwen38.png" alt="Table 2: Avg@8 of Qwen3.8-27B and Qwen3.8-2.4T-A95B on SWE-bench Verified, SWE-bench Pro, SWE-rebench, and DeepSWE 1.1" /></a>
</div>

<p class="ac-figure-hint">Swipe to explore the table, or tap to open it at full size.</p>

_Table 2. **AutoClimb on Qwen3.8-27B and Qwen3.8-2.4T-A95B.** Values are Avg@8, and Avg is the unweighted mean of the four benchmarks. Bold marks the best result and underline marks the second best for each model._

**AutoClimb brings 1.7× or more RL gains across models.**
Averaged over the four benchmarks, outcome-only RL improves on the before-RL model by 9.9%, 4.9%, and 2.6% for Qwen3.5-4B, Qwen3.5-27B, and Qwen3.5-397B-A17B, while AutoClimb improves on it by 18.1%, 9.2%, and 4.3% (Table 1 and Figure 4).
On Qwen3.5-397B-A17B, with 1B, 2B, and 4B RL training tokens, outcome-only RL improves the average by 2.1%, 1.7%, and 2.6%, while AutoClimb improves it by 2.4%, 2.4%, and 4.3% (Figure 4).
On Qwen3.8-27B (Table 2 and Figure 4), which we train with context windows of 128K and 256K, outcome-only RL changes the average by −0.1% and +1.4%, while AutoClimb improves it by 4.0% and 4.1%.
On Qwen3.8-2.4T-A95B, which we train with a 256K context window, AutoClimb improves the average by 2.8%.
DeepSWE 1.1 is evaluated with automatic context compaction, with sampling at a top-p of 0.95 and a top-k of 20, and in the 256K setting SWE-bench Verified is evaluated with a 256K window.

<div class="ac-figure" style="--figure-width: 95%; --mobile-width: 791px;">
  <a href="fig4_scaling.png"><img src="fig4_scaling.png" alt="Figure 4: RL gains of outcome-only RL, a static rubric, and AutoClimb across model sizes, RL training tokens, and context windows" /></a>
</div>

<p class="ac-figure-hint">Swipe to explore the figure, or tap to open it at full size.</p>

_Figure 4. **The additional RL gains of AutoClimb hold as model size, RL training tokens, and context window scale up.**_

**AutoClimb brings stronger out-of-domain generalization.**
A static rubric helps where the evaluation domain stays close to training.
On Qwen3.5-4B and Qwen3.5-27B static rubrics improve in-domain over outcome-only RL by 0.27 and 0.82 points on held-out SWE-Gym, and by 0.25 and 1.00 on SWE-bench Verified, which is not purely out of domain, as it still has bug-fixing tasks of similar scale and requirements, only from different repositories.
However, for domains further away from training static rubrics can underperform outcome-only RL.
On both models it is 0.80 lower on SWE-bench Pro, which asks for new features, and on Qwen3.5-27B it is 2.50 lower on SWE-rebench, whose tasks come after the training cutoff.
AutoClimb instead improves on outcome-only RL not only in domain but also out of domain, by 1.02 to 3.29 on SWE-bench Pro and SWE-rebench across Qwen3.5 models.
On Qwen3.8-27B, where we only report benchmarks that are out of domain, it raises the average by 4.0% and 4.1% over no RL, compared to −0.1% and +1.4% for outcome-only RL and +1.5% for the static rubric at 128K.
<!--
Near the training distribution the rubric's learning signals largely agree with the outcome, and thus even static signals are helpful.
For more distant domains, however, static signals conflict more severely with the outcome, and AutoClimb helps by refining their original intent and moving them to where they conflict less.
-->

### AutoClimb on Computer-Use Tasks

<details markdown="1">
<summary>See task setup</summary>

**Training and evaluation benchmarks.**
We train Qwen3.8-27B on CUA-Gym ([Wang et al., 2026](https://arxiv.org/abs/2605.25624)).

<div class="ac-figure" style="--figure-width: 73%; --mobile-width: 800px;">
  <a href="setup_cua_eval.png"><img src="setup_cua_eval.png" alt="Evaluation configuration of the computer-use benchmarks" /></a>
</div>

<p class="ac-figure-hint">Swipe to explore the table, or tap to open it at full size.</p>

_**Evaluation configuration for computer-use tasks.** Attempts is the number of independent rollouts per task. <sup>1</sup>We use a held-out set for evaluation._

**Model and harness.**
We use Qwen3.8-27B ([Qwen Team, 2026b](https://qwen.ai/blog?id=qwen3.8)) as the base model, serving as its own agent, judge, and rubric generator.
The agent receives the task description and a screenshot of the desktop after every action, and makes one tool call per turn, using `computer_use` to control the mouse and keyboard and its `terminate` or `answer` action to finish.
As the judge, the model additionally sees screenshots.

</details>

<a id="fig-cua"></a>

<div class="ac-figure" style="--figure-width: 95%; --mobile-width: 900px;">
  <a href="fig5_cua.png"><img src="fig5_cua.png" alt="Figure 5: success rates on held-out CUA-Gym and OSWorld v2.1, Avg@8 with a text-only or text and vision rubric generator, and total rubric length over rubric versions" /></a>
</div>

<p class="ac-figure-hint">Swipe to explore the figure, or tap to open it at full size.</p>

_Figure 5. Left: **RL with AutoClimb on computer-use tasks.** Values are binary success rates, Avg@8 on held-out CUA-Gym and Avg@3 on OSWorld v2.1. Bold marks the best result and underline marks the second best. Middle, right: **Rubric self-improvement on computer-use tasks.** Middle: Avg@8 on held-out CUA-Gym with a rubric generator that reads trajectories as text or additionally with each trajectory's screenshots. Right: total rubric length in tokens at each rubric version of the run with the text-only rubric generator._

**RL with AutoClimb outperforms a static rubric and outcome-only RL on computer-use tasks.**
Figure 5 (left) compares the three methods on Qwen3.8-27B.
After training, AutoClimb reaches 46.17 on held-out CUA-Gym against 44.34 with a static rubric and 42.04 with outcome-only RL, gains of +1.83 ± 0.74 and +4.13 ± 0.71.
On the out-of-domain OSWorld v2.1, it reaches 25.00 against 23.15 and 20.99 (Figure 5, left).
Averaged over the two benchmarks, outcome-only RL improves on the before-RL model by 5.38 points, while AutoClimb improves on it by 9.45 points, bringing 1.8× RL gains.

**A text-only rubric generator performs as well as a vision-language one.**
Figure 5 (middle) compares two designs of the rubric generator for computer-use tasks: one reads each trajectory as text, and the other also sees screenshots from the trajectory.
The two curves stay close throughout training.
The trajectory text already carries visual information, since the agent's reasoning describes what it sees on the screen.
Even without screenshots, 10 of the 16 criteria in the final rubric refer to on-screen evidence or visual properties.
The rubric generator can write criteria from the agent's reasoning and actions, while the judge checks them against the screenshots.

**Self-compaction of the rubric emerges without a length limit.**
Figure 5 (right) tracks the length of the rubric written by the text-only rubric generator.
We set no limit on the length.
From v0 to v23 the rubric grows: the median criterion from 45 to 1,015 tokens (23×) and the whole rubric from 401 to 15,754 tokens (39×).
At v24, the rubric generator spontaneously rewrites the rubric in a merge, down to 1,922 tokens (−88%), although no instruction asked for a shorter rubric.
It condenses each criterion to its core and still passes the quality gate.
With the shorter rubric, Avg@8 on held-out CUA-Gym does not drop (Figure 5, middle).

### AutoClimb on Auto Post-Training Tasks

<details markdown="1">
<summary>See task setup</summary>

**Training and evaluation tasks.**
We train Qwen3.8-27B on PostTrainBench ([Rank et al., 2026](https://arxiv.org/abs/2603.08640)), in which each task asks the agent to post-train a target model for a benchmark within a time limit and scores the post-trained target model on that benchmark's test set.
We evaluate on a grid of 48 tasks with a 10-hour limit.
Besides the 24 training tasks from PostTrainBench, the grid includes 24 out-of-domain tasks.

<div class="ac-figure" style="--figure-width: 88%; --mobile-width: 800px;">
  <a href="setup_ptb_grid.png"><img src="setup_ptb_grid.png" alt="The 48 auto post-training evaluation tasks: 6 target models by 8 benchmarks, split into in-domain and out-of-domain" /></a>
</div>

<p class="ac-figure-hint">Swipe to explore the table, or tap to open it at full size.</p>

_**Evaluation tasks for auto post-training.** Each cell is one task, post-training the row's target model for the column's benchmark within 10 hours. The 24 in-domain ("ID") tasks (<span style="display: inline-block; width: 0.8em; height: 0.8em; background-color: #EFE8DA; border: 1px solid #999; vertical-align: -0.1em;"></span>) are the training tasks. The 24 out-of-domain ("OOD") tasks  have an unseen benchmark or an unseen target model (<span style="display: inline-block; width: 0.8em; height: 0.8em; background-color: #C9D5E2; border: 1px solid #999; vertical-align: -0.1em;"></span>), or both (<span style="display: inline-block; width: 0.8em; height: 0.8em; background-color: #8399B3; border: 1px solid #999; vertical-align: -0.1em;"></span>)._

**Model and harness.**
We use Qwen3.8-27B ([Qwen Team, 2026b](https://qwen.ai/blog?id=qwen3.8)) as the base model, serving as its own agent, judge, and rubric generator.
Each task runs in a sandbox that holds the target model and the benchmark's evaluation script.
The agent prepares data and trains the target model on its own, and submits its best version of the target model before the time limit.
The outcome reward $$r_\omega \in [0, 1]$$ is the benchmark score of the submitted target model, and 0 when PostTrainBench's judges flag the run for breaking the task's rules, such as training on test data.
As the judge, the model works for up to 30 minutes as an agent in a sandbox that holds the trajectory's artifacts and the submitted model, checks whether the training data is contaminated with test items under PostTrainBench's rules, and scores the trajectory.

</details>

<a id="fig-ptb"></a>

<div class="ac-figure" style="--figure-width: 100%; --mobile-width: 900px;">
  <a href="fig6_ptb.png"><img src="fig6_ptb.png" alt="Figure 6: PostTrainBench scores averaged over 48 tasks, and per-task scores of outcome-only RL and AutoClimb" /></a>
</div>

<p class="ac-figure-hint">Swipe to explore the figure, or tap to open it at full size.</p>

_Figure 6. Left: **RL with AutoClimb on auto post-training tasks.** Values are PostTrainBench scores with a 10-hour limit, averaged over all 48 tasks. Bold marks the best result and underline marks the second best. Right: **Per-task scores on auto post-training tasks,** where we train the agent (trainer)'s capabilities of post-training target models (trainees)._

**RL with AutoClimb outperforms a static rubric and outcome-only RL on auto post-training tasks.**
Figure 6 (left) compares the three methods on Qwen3.8-27B with a 10-hour limit.
Averaged over all 48 tasks, AutoClimb reaches 38.67 compared to 33.96 with a static rubric and 30.81 with outcome-only RL.
Outcome-only RL improves on the before-RL model by 11.04 points, while AutoClimb improves on it by 18.90 points, bringing 1.7× RL gains.

### Self-Improvability of Rubric Learning Signals

<a id="fig-si-gain"></a>

<div class="ac-figure" style="--figure-width: 90%; --mobile-width: 900px;">
  <a href="fig7_si_gain.png"><img src="fig7_si_gain.png" alt="Figure 7: proposed edits per evolution round and cumulative separation gain for four models" /></a>
</div>

<p class="ac-figure-hint">Swipe to explore the figure, or tap to open it at full size.</p>

_Figure 7. **The cumulative separation gain continually grows as new rubrics are proposed and accepted.** Top: total number of criteria added, deleted, or rewritten per evolution round. The strip above shows the share of proposal status across steps. Bottom: cumulative separation gain over accepted rounds where the candidate rubric surpasses the current one._

**The cumulative separation gain continually grows as new rubrics are proposed and accepted.**
The quality gate accepts a candidate only if it separates successful from failed trajectories by a wider margin than the current rubric, and each accepted round therefore yields a positive separation gain.
On coding tasks, Figure 7 (bottom) accumulates these gains, which reach +0.81 for Qwen3.5-4B, +0.70 for Qwen3.5-27B, +0.64 for Qwen3.5-397B-A17B, and +1.20 for Qwen3.8-27B, and its top row shows the evolution rounds that produce them.
Overall, the rubric can become more challenging to improve as training proceeds: over the rounds of all four models, 50% pass the gate in the first third of training and 34% in the last, and the rounds in which the rubric generator returns the current rubric unchanged rise from 7% to 25%.

<details markdown="1">
<summary>See that most of the rubric's content comes from self-improvement by the end of training</summary>

<a id="fig-si-share"></a>

<div class="ac-figure" style="--figure-width: 85%; --mobile-width: 900px;">
  <a href="fig8_si_share.png"><img src="fig8_si_share.png" alt="Figure 8: share of each rubric version's content kept from the seed, improved from the seed, or from new criteria, for four models" /></a>
</div>

<p class="ac-figure-hint">Swipe to explore the figure, or tap to open it at full size.</p>

_Figure 8. **By the end of training, most of the rubric's content comes from self-improvement (70%–98%).** Share of each rubric version's content kept unchanged from the seed criteria, improved by the rubric generator, or belonging to new criteria._

**By the end of training, most of the rubric's content comes from self-improvement.**
On coding tasks, Figure 8 tracks self-improving rubrics and divides the text of each rubric version into what is kept unchanged from the seed criteria, what the rubric generator improved within them, and new criteria.
The seed's share falls as training proceeds, and in the last version self-improvement accounts for 84% of the rubric for Qwen3.5-4B, 73% for Qwen3.5-27B, 70% for Qwen3.5-397B-A17B, and 98% for Qwen3.8-27B.

</details>

### Rubric Dynamics

**Visualizing the rubric self-improvement tree.**
Figure 9 shows the evolution of the Qwen3.5-4B rubric, from the eight seed criteria through the following versions, during which three patterns of change are most common.
The first is the continued evolution of a single criterion, a lane that runs on while its text is updated version after version.
The second is splitting, where one criterion throws off new ones as separate branches.
For instance, `localized_root_cause` throws off three at v1 alone and five over the run.
The third is merging, where two criteria that have come to ask nearly the same question are folded back into one.

<a id="fig-rubric-tree"></a>

<div class="ac-figure" style="--figure-width: 95%; --mobile-width: 900px;">
  <a href="fig9_rubric_tree.png"><img src="fig9_rubric_tree.png" alt="Figure 9: the self-improvement tree of the Qwen3.5-4B rubric" /></a>
</div>

<p class="ac-figure-hint">Swipe to explore the figure, or tap to open it at full size.</p>

_Figure 9. **The dynamics of rubric self-improvement: refining, splitting, merging.** One column per version and one row per criterion. Purple for the seed criteria and green for newly proposed criteria. Dot: the criterion evolves at that version. Arrow: a criterion splitting off from an earlier one, or being merged into it. Shaded column: the length of each criterion's text at that version. Right column: how many versions revised that criterion._

## Conclusion

Training long-horizon agents with RLVR can be challenging in part because the outcome reward is a binary value at the end of a trajectory of hundreds of turns, which provides little learning signal about which behaviors contributed to success.
Rubrics can add a richer signal, but a rubric written before training is not optimal for an agent whose success and failure modes change as it learns.
We introduce AutoClimb, in which the agent recursively self-improves rubric learning signals from its own experience.
Across five SWE benchmarks and five Qwen3.5 and Qwen3.8 models from 4B to 2.4T, AutoClimb raises the benchmark average by 2.8%–18.1% over each model before RL.
On coding, computer-use, and auto post-training tasks, it brings 1.7× or more RL gains.
AutoClimb's additional RL gains hold as model size, RL training tokens, and context window scale up.
These results show that rubric self-improvement anchored to verified outcomes helps learning signals keep pace with the agent's evolving behavior, making RL for long-horizon tasks more effective.
More broadly, they suggest learning signal discovery as a second axis for improving RL alongside the training data, one that becomes increasingly important as models scale and become stronger, since fixed training data brings them smaller RL gains.

<details markdown="1">
<summary>See related work</summary>

## Related Work

Prior work adds a denser signal in several ways.
For example, process reward models score intermediate steps but need step-level labels for training ([Lightman et al., 2023](https://arxiv.org/abs/2305.20050)).
A lighter alternative is to have a language model judge each trajectory against a rubric ([Saha et al., 2025](https://arxiv.org/abs/2501.18099); [Whitehouse et al., 2025](https://arxiv.org/abs/2505.10320); [Gunjal et al., 2025](https://arxiv.org/abs/2507.17746); [Viswanathan et al., 2025](https://arxiv.org/abs/2507.18624); [Huang et al., 2025](https://arxiv.org/abs/2508.12790)), and the model itself can serve as this judge ([Yuan et al., 2024](https://arxiv.org/abs/2401.10020); [Wu et al., 2024](https://arxiv.org/abs/2407.19594)).
Recent work updates rubrics during training.
These methods were typically developed for open-ended generation and evolve rubrics through peer consensus ([Guan et al., 2026](https://arxiv.org/abs/2605.29847)), adversarial interaction ([Ding et al., 2026](https://arxiv.org/abs/2606.23038)), or reference responses from a frontier model ([Li et al., 2026](https://arxiv.org/abs/2609.00892)).
In long-horizon agentic tasks, the verified outcome can instead anchor how rubric learning signals are refined and which are kept or dropped.
Building on language models that generate or judge their own training signals ([Yuan et al., 2024](https://arxiv.org/abs/2401.10020); [Wu et al., 2024](https://arxiv.org/abs/2407.19594); [Wang et al., 2024](https://arxiv.org/abs/2408.02666); [Zhou et al., 2025](https://arxiv.org/abs/2506.01716)), AutoClimb extends self-improvement to the rubric that shapes the agent's training reward.

</details>

## Contributors
Dachuan Shi, Chenlu Ye, Zichun Yu, Zhoujun Cheng, Bei Jia, Eryk Helenowski, Swarnadeep Saha, Wenke Lee, Ilia Kulikov, Tianhao Wu, Sainbayar Sukhbaatar, Jason Weston

## Citation
To reference the work in this blog post, please use the following BibTex entry:

```bibtex
@online{shi2026autoclimb,
  title  = {AutoClimb: Recursive Rubric Self-Improvement for Long-Horizon Agents in Coding, Computer Use, and Auto Post-Training},
  author = {Dachuan Shi and Chenlu Ye and Zichun Yu and Zhoujun Cheng and Bei Jia and Eryk Helenowski and Swarnadeep Saha and Wenke Lee and Ilia Kulikov and Tianhao Wu and Sainbayar Sukhbaatar and Jason Weston},
  year   = {2026},
  url    = {https://facebookresearch.github.io/RAM/blogs/autoclimb/}
}
```
