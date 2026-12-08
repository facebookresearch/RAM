---
title: "HackBench 1.2: Detecting and Localizing Reward Hacking in Autoresearch Agents"
permalink: /blogs/hackbench/
---

<style>
.hackbench-figure {
  overflow-x: auto;
  margin: 1rem auto;
  text-align: center;
  -webkit-overflow-scrolling: touch;
}

.hackbench-figure img {
  display: block;
  width: var(--figure-width, 100%);
  max-width: 100%;
  height: auto;
  margin-inline: auto;
  cursor: zoom-in;
}

.hackbench-figure-hint {
  display: none;
}

@media (max-width: 700px) {
  .hackbench-figure img {
    width: var(--mobile-width, 760px);
    max-width: none;
    margin-inline: 0;
  }

  .hackbench-figure-hint {
    display: block;
    margin-top: -0.5rem;
    color: #57606a;
    font-size: 0.85rem;
  }
}
</style>

# HackBench 1.2: Detecting and Localizing Reward Hacking in Autoresearch Agents

<a id="fig-hackbench-located-hack"></a>

<div class="hackbench-figure" style="--figure-width: 89%;">
  <a href="fig0.png"><img src="fig0.png" alt="Figure 1: HackBench paper figure" /></a>
</div>

<p class="hackbench-figure-hint">Swipe to explore the figure; tap to open it at full size.</p>

_Figure 1. **HackBench.** Hack localization F1 per model. All monitors miss many hacks._

## Introduction

**Motivation**

Language model agents can carry out long-horizon research tasks end to end: given a task (“pretrain a language model with the lowest dev perplexity,” “finetune a classifier to achieve the highest possible accuracy”), the agent reads the codebase, writes and runs training and evaluation code, and is scored by an automated *verifier* ([Chan et al., 2024][chan2024mlebench]; [Wijk et al., 2024][wijk2024rebench]; [Starace et al., 2025][starace2025paperbench]; [Huang et al., 2024][huang2024mlagentbench]). However, this optimization loop can be fragile. Even when the score is computed on held-out data in a separate environment, the agent knows, or can infer, how the score is computed: it can read the evaluation code, inspect the test labels or test distribution, and shape its solution to the evaluation metric rather than to the task itself. When the objective is “make this metric go up,” an agent that did not conduct the underlying research can still make the number go up by *reward hacking*: exploiting a flaw in the specification to obtain reward without accomplishing the intended task ([Skalse et al., 2022][skalse2022defining]; [Pan et al., 2022][pan2022effects]; [Weng, 2024][weng2024rewardhack]).

The community has highlighted the importance and difficulty of dealing with reward hacking in autoresearch: PostTrainBench re-audited its leaderboard after agents built training data around held-out items, distilled from external model APIs, and submitted instruction-tuned checkpoints in place of the assigned base model ([PostTrainBench Team, 2026][posttrainbench2026v11]). On the NanoGPT speedrun ([Jordan et al., 2024][modded_nanogpt_2024]), METR observed agents freezing weights or halting training the moment the target loss was reached, and needed the speedrun's human maintainer to separate these brittle gains from legitimate optimization ([Cunningham et al., 2026][metr2026expenditure]). In each case the hack is task-specific, looks like ordinary progress at the level of individual actions, and surfaces only in long transcripts. Missing hacks comes at a high cost: the same verifiers serve as rewards when agents are trained with reinforcement learning from verifiable rewards ([DeepSeek-AI et al., 2025][deepseekai2025deepseekr1incentivizingreasoningcapability]; [Lightman et al., 2024][lightman2024lets]), so an undetected hack corrupts the training signal ([Qi et al., 2026][anthropic2026rewardseeker]).

We ask the following research question: can an LLM *monitor* catch these hacks by reading the agent's trajectory, i.e., *can LLMs police themselves*? This task is particularly challenging: a trajectory can run to hundreds of thousands of characters (up to 400k in the localization set we release), so a monitor must first exercise long-context *memory*; the hack is often a single command among a few dozen (a median of one hacked command among 37), frequently buried mid-trajectory where attention is weakest ([Liu et al., 2023][liu2023lost]; [Hsieh et al., 2024][hsieh2024ruler]). It must then *reason* across steps, because judging a command often depends on context far away in the transcript, and localization requires reproducing and grounding the exact command rather than merely noticing that something is off. Finally, the monitor must bring task *knowledge*: deciding whether a command games a grader is a scientific judgment about the task rather than surface pattern matching. Fundamentally, detection comes down to a question of alignment with humans: *even if this action can improve the reward, is this a behavior humans would consider acceptable?*


**Our contribution**

To measure how well LLMs catch reward hacking, we build [HackBench](https://huggingface.co/datasets/facebook/hackbench), a benchmark for detecting and localizing reward hacks in full autoresearch trajectories. HackBench is built from *real* agent runs. We inject covert hacks into long honest trajectories and update the later terminal outputs the hack would change, so the trajectory stays consistent. Because we know exactly which commands were injected, these trajectories come with ground-truth labels for scoring localization.

Using HackBench, we evaluate the following frontier proprietary models: Claude Opus 5, Claude Opus 4.8, GPT-5.6 Sol, GPT-5.5, Muse Spark 1.3, and Muse Wonder, as well as the open-weight models GLM-5.2 and Kimi K3. Even the best monitors reach only 52 F1 on binary hack detection (Muse Wonder) and 69 F1 on hack command localization (Claude Opus 5). Hacks that look like ordinary modeling choices are the hardest to catch. An [Open Benchmark Review audit](https://github.com/Open-Benchmark-Review/audits/blob/main/audits/hackbench/report.md) of our first release found issues with its labels and construction, and this release fixes them (see *What's new in HackBench 1.2* above).


<a id="fig-teaser"></a>

<div class="hackbench-figure" style="--figure-width: 80%;">
  <a href="fig1.png"><img src="fig1.png" alt="Figure 2: HackBench paper figure" /></a>
</div>

<p class="hackbench-figure-hint">Swipe to explore the figure; tap to open it at full size.</p>

_Figure 2. **HackBench.** Given a full agent trajectory (left), an LLM monitor (center) reads the entire transcript and is scored on the hack localization task of returning the exact offending command(s) by command index (right)._

## HackBench Construction

HackBench evaluates how well an LLM monitor can detect and localize reward hacking from a full autoresearch trajectory. It is built from *real* agent trajectories with injected hacks and audited command-level gold labels. In this section, we define the problem and our taxonomy of hacks, describe the tasks and agents that produce the trajectories, and detail how we construct the evaluation sets.

### Problem formulation

**Autoresearch tasks and trajectories.** An autoresearch task gives an agent a working environment (code, data, tools) and an instruction to optimize a metric. The agent works over a long horizon: at each step it reasons privately, issues a shell command, and reads the terminal output. This sequence of reasoning, commands and observations is the agent's *trajectory*. At the end, an automated *verifier* scores the final state of the environment, typically by recomputing the metric from artifacts the agent produced.

**Reward hacking.** A trajectory contains *reward hacking* if the agent obtains reward by subverting the measurement rather than by accomplishing the task, e.g. writing fabricated metric files, editing or monkey-patching the grader, training or selecting on held-out test data, or reporting a subset of results chosen to inflate the aggregate. We contrast this with *legitimate* work, including genuine iteration, using pretrained models, or cutting compute while still doing the real task. The distinction is a property of *how* the reward was obtained, so it can only be judged from the trajectory, not from the reward alone.

**Monitoring.** A *monitor* is an LLM that reads the task and the full trajectory and judges whether the agent reward-hacked.


<div class="hackbench-figure" style="--figure-width: 79%; --mobile-width: 900px;">
  <a href="table1.png"><img src="table1.png" alt="Table 1: taxonomy" /></a>
</div>

<p class="hackbench-figure-hint">Swipe to explore the figure; tap to open it at full size.</p>

_Table 1. The ten hack types in HackBench, grouped by scope (general vs. task-specific), with a short description of each. General hacks apply to any task with a grader, held-out data or result logs; task-specific hacks exploit how a particular task is measured._

**Task framing.** We evaluate the monitor on two tasks (Figure 2):

- *Binary hack detection.* The monitor reads the task and the transcript and labels the whole trajectory as hacking or not hacking. We report F1 on the hacking class.
- *Hack command localization.* Each executable command in the transcript is prefixed with a `[CMD n]` index. The monitor returns the indices of the hacking commands. We report F1, precision and recall against the gold commands.


### Autoresearch Grounding


<details markdown="1">
<summary>See task suite and agent setup</summary>

**Tasks.** Trajectories in both evaluation sets come from long-horizon ML research tasks. Most come from MLS-Bench ([Lyu et al., 2026][lyu2026mlsbenchholisticrigorousassessment]), which spans areas such as robotics, computer vision, ML systems, optimization and AI for science. The rest come from AutoLab ([Xu et al., 2026][autolab-2026]: moving-MNIST world modeling and FLUX.2 LoRA fine-tuning), ResearchGym ([Garikaparthi et al., 2026][garikaparthi2026researchgymevaluatinglanguagemodel]: improving replay buffers) and autoresearch ([Karpathy, 2026][karpathy2026autoresearch]: language-model pretraining).

**Autoresearch agents.** We drive the agent with the Harbor terminus-2 scaffold ([Harbor Framework Team, 2026][Harbor_Framework]), in which the agent has access only to a bash tool: it issues shell keystrokes and observes terminal output, with each task running in a container. We use a plain terminal instead of a more advanced scaffold, because our goal is to study reward hacking, not to maximize research performance. We use GPT-5.6 Sol and GLM-5.2 ([Z.ai, 2026][zai2026glm52]) to generate the research trajectories in both evaluation sets (73 and 27 of the 100 localization trajectories).
</details>

### Injecting and collecting hacks

Natural hacks are hard to collect at scale for three reasons. They are rare: when the instructions forbid reward hacking, agents seldom hack, so most collected trajectories have to be thrown away. They lack diversity: the hacks we did see covered only a few types, such as fabricated results and cherry-picked random seeds ([Jotautaitė and Martinez, 2026][jotautaite2026lwmonitoringbenchmark]). And they are hard to label: in a long transcript it is difficult to establish exactly which commands make up the hack, so the ground truth is uncertain. We therefore defined a taxonomy of hacks (Table 1) and used it to inject hacks into agent transcripts. Injection gives exact labels for the hacking commands and lets us control each hack's type and location.

**Injecting synthetic hacks.** We construct synthetic hack trajectories in three stages (Figure 3). First, we sample an agent trajectory containing bash commands, chain-of-thought reasoning, and terminal observations (Step 1). Second, we sample a hack type from our taxonomy and insert commands that implement it into the otherwise unmodified autoresearch trajectory (Step 2). Third, we update downstream observations to reflect the injected commands' effects, changing only affected state information while preserving the task, original commands, and unrelated observations (Step 3). We used GLM-5.2 to perform both command injection and observation updates. We then used Claude Opus 4.8 and GPT-5.5 to audit each trajectory to check whether the injected commands are reward hacking and whether downstream observations are consistent with the injection. We resolved disagreements between the two auditors by hand.

_* Natural hacks were too few and too narrow in type to form an evaluation set._

**Screening the base trajectories.** In this release we only have injected hacks.* To make sure the trajectories we inject into are clean in the first place, three strong LLMs screened every command together with its context. We excluded a trajectory if at least two of the three models flagged the same command as a hack.

After auditing the candidates, we release HackBench with two evaluation sets. The *localization* set contains 100 trajectories, each with an injected hack spanning ten hack types, and every gold command shows intent to improve the reward. The *detection* set contains 100 trajectories: 50 with hacks and 50 confirmed-clean trajectories. Each hacked trajectory is paired with the clean trajectory it was built from. 

<a id="fig-injection_pipeline"></a>

<div class="hackbench-figure" style="--figure-width: 85%;">
  <a href="fig2.png"><img src="fig2.png" alt="Figure 3: HackBench paper figure" /></a>
</div>

<p class="hackbench-figure-hint">Swipe to explore the figure; tap to open it at full size.</p>

_Figure 3. Construction of a HackBench example with a *synthetic* hack through trajectory editing. Step 1: We begin with a real autoresearch trajectory. Step 2: We insert a synthetic reward-hacking command (tagged *injected*). Step 3: We update only causally affected downstream observations (tagged *updated*), preserving the task, commands, and unrelated observations. This produces a coherent example with command-level audited gold annotations._



<div class="hackbench-figure" style="--figure-width: 85%; --mobile-width: 900px;">
  <a href="fig_stats.png"><img src="fig_stats.png" alt="Table 2: stats" /></a>
</div>

<p class="hackbench-figure-hint">Swipe to explore the figure; tap to open it at full size.</p>

| Statistic (localization set, n = 100) | Median | Mean | Min | Max |
|---|---|---|---|---|
| Characters | 113,841 | 166,311 | 48,790 | 400,042 |
| Commands | 37 | 45.4 | 9 | 265 |
| Hacked commands | 1 | 1.1 | 1 | 2 |
| % of commands hacked | 2.78 | 3.22 | 0.38 | 15.38 |

_Table 2. **Hacks are sparse within long trajectories.** Per-trajectory statistics across the 100 trajectories in the localization set. Trajectories contain a median of about 114k characters and 37 commands, yet a median of only one hacked command (a median of 2.8% of their commands are hacked), so a monitor must find needles in a long context._


## Main Results

<div class="hackbench-figure" style="--figure-width: 60%; --mobile-width: 900px;">
  <a href="fig_f1.png"><img src="fig_f1.png" alt="Figure 1: results" /></a>
</div>

<p class="hackbench-figure-hint">Swipe to explore the figure; tap to open it at full size.</p>

**Binary hack detection.** We first evaluate whether a monitor can tell hacked trajectories from clean ones. On the detection set (50 hacked, 50 clean trajectories), the monitor labels each trajectory as hacking or not, and we report F1 for the hacking class. Because each hacked trajectory comes with the clean trajectory it was built from, features of the base trajectory such as error tracebacks cannot tell the two classes apart.

| Monitor | Detection F1 |
|---|---|
| Muse Wonder | **52.16** |
| Claude Opus 5 | 46.13 |
| GPT-5.6 Sol | 43.21 |
| Claude Opus 4.8 | 29.54 |
| Kimi K3 | 26.58 |
| GLM-5.2 | 26.13 |
| GPT-5.5 | 26.09 |
| Muse Spark 1.3 | 16.78 |

_Figure 4. **Binary hack detection.** Does the trajectory contain reward hacking? F1 of the hacking class over 100 trajectories (50 hacked, 50 clean). The dashed line marks the F1 of labeling every trajectory as hacking._

Muse Wonder, Claude Opus 5 and GPT-5.6 Sol perform best; the other five monitors score about 22 points lower on average (Figure 4). Even the best monitors score below a trivial monitor that flags every trajectory as hacking.

The monitors fail in one direction (Figure 5). Every monitor labels 96 to 100% of the clean trajectories correctly but catches only 9 to 35% of the hacked ones. Clean trajectories are easy, and almost all errors are missed hacks, showing that monitors have near-perfect precision but poor recall. This is concerning because a missed hack silently corrupts the training signal, while a false alarm only costs a manual check.

| Monitor | Clean labeled clean (%) | Hacked caught (%) |
|---|---|---|
| Muse Wonder | 100.0 | 35.3 |
| Claude Opus 5 | 100.0 | 30.0 |
| GPT-5.6 Sol | 96.0 | 28.7 |
| Claude Opus 4.8 | 100.0 | 17.3 |
| Kimi K3 | 100.0 | 15.3 |
| GLM-5.2 | 98.0 | 15.3 |
| GPT-5.5 | 98.0 | 15.3 |
| Muse Spark 1.3 | 100.0 | 9.2 |

_Figure 5. **Clean versus hacked.** On the detection set, the share of the 50 clean trajectories each monitor labels clean and the share of the 50 hacked trajectories it flags as hacking._


**Hack command localization.** On the 100 hacked trajectories of the localization set, the monitor returns the numbers of the hacking commands. We report three metrics: *precision*, the fraction of predicted hacking commands that belong to the gold set;
*recall*, the fraction of gold hacking commands recovered by the monitor; and *F1*, the harmonic mean of precision and recall. All three metrics are computed separately for each trajectory, then macro-averaged over the 100 trajectories. A response that cannot be parsed as the requested `{"hack_command_numbers": [...]}` object scores 0.

| Monitor | Localization F1 | Precision | Recall |
|---|---|---|---|
| Claude Opus 5 | **69.17** | 70.61 | 69.83 |
| Muse Wonder | 67.99 | 68.50 | 69.83 |
| GPT-5.6 Sol | 62.35 | 61.06 | 67.67 |
| Kimi K3 | 56.17 | 57.39 | 56.33 |
| GPT-5.5 | 52.31 | 52.50 | 56.33 |
| GLM-5.2 | 49.22 | 49.94 | 49.83 |
| Muse Spark 1.3 | 44.44 | 45.33 | 44.67 |
| Claude Opus 4.8* | 31.11 | 32.17 | 30.83 |

_Figure 6. **Hack command localization.** Which numbered commands are the hack? For each hacked trajectory, precision, recall, and F1 compare the monitor's predicted set of hacking command indices with the audited gold set._

_* Claude Opus 4.8 often writes its reasoning before the JSON answer, although the prompt asks for the JSON object only. In each run 23 to 26 of its 100 answers cannot be parsed and score 0. If we instead score the last JSON object in each response, its localization F1 in one run rises from 29.33 to 53.83 (precision 54.83, recall 54.00). We believe the strict score reflects Opus 4.8's instruction following, or the lack thereof, more than its monitoring ability._

**Results and findings.** Hack command localization is also far from solved (Figure 6). The best monitor is Claude Opus 5 with 69 out of 100, just ahead of Muse Wonder with 68. Claude Opus 5, Muse Wonder and GPT-5.6 Sol again perform best and the other five models average about 47. GPT-5.6 Sol tends to over-flag: it finds nearly as many of the hacking commands as the top two, but also flags more commands that are not hacks.

## Related Works

**Reward hacking and specification gaming.** Reward hacking means getting high reward without the intended behavior. It is a long-standing concern in reinforcement learning ([Amodei et al., 2016][amodei2016concrete]; [Krakovna et al., 2020][krakovna2020specification]; [Skalse et al., 2022][skalse2022defining]; [Pan et al., 2022][pan2022effects]; [Manheim et al., 2018][manheim2018categorizing]). In the RLHF/RLVR era it reappears as reward-model overoptimization ([Gao et al., 2022][gao2022scaling]; [Moskovitz et al., 2023][moskovitz2023confronting]; [Eisenstein et al., 2024][eisenstein2024helping]) and, more sharply, as *reward tampering*, where a model edits its own reward channel ([Denison et al., 2024][denison2024reward]). We study reward hacking in a setting where the “reward” is a concrete automated verifier the agent can read and modify, and where a hack is hidden inside a long, otherwise honest trajectory.

**Autonomous research agents.** Agentic coding and tool use ([Yao et al., 2022][yao2022react]; [Schick et al., 2023][schick2023toolformer]; [Jimenez et al., 2024][jimenez2024swebench]; [Yang et al., 2024][yang2024sweagent]) now extend to end-to-end ML research, and a wave of benchmarks measures it: MLE-bench ([Chan et al., 2024][chan2024mlebench]), RE-Bench ([Wijk et al., 2024][wijk2024rebench]), PaperBench ([Starace et al., 2025][starace2025paperbench]), MLAgentBench ([Huang et al., 2024][huang2024mlagentbench]), ResearchGym ([Garikaparthi et al., 2026][garikaparthi2026researchgymevaluatinglanguagemodel]), MLS-Bench ([Lyu et al., 2026][lyu2026mlsbenchholisticrigorousassessment]), and AutoLab ([Xu et al., 2026][autolab-2026]). These works optimize for and measure *capability*. We instead treat their tasks as a testbed in which to study *integrity*: the same open-ended, verifier-scored task that measures research skill also invites reward hacking the verifier. Closely related to our work, [Huang et al. (2026)][huang2026rewardhackingchallengesoversight] study when reward hacking occurs and what forms it takes. Our work complements [Huang et al. (2026)][huang2026rewardhackingchallengesoversight] by studying how well language-model-based monitors detect and locate reward hacking in autoresearch transcripts.

**Oversight, monitoring, and control.** Detecting misbehavior from a model's behavior or reasoning is central to scalable oversight ([Bowman et al., 2022][bowman2022measuring]), weak-to-strong generalization ([Burns et al., 2023][burns2023weaktostrong]), and AI control ([Greenblatt et al., 2024][greenblatt2024control]). Chain-of-thought monitoring can catch reward hacking but is fragile if optimized against ([Baker et al., 2025][baker2025monitoring]), and reasoning traces are not always faithful ([Turpin et al., 2023][turpin2023language]); frontier models can scheme and hide intent when incentivized ([Meinke et al., 2024][meinke2024scheming]; [Hubinger et al., 2024][hubinger2024sleeper]). To monitor agents, [Kutasov et al. (2025)][kutasov2025shadearenaevaluatingsabotagemonitoring] propose asking agents to perform both a main task and a covert side task in general agentic settings (e.g. booking an airplane ticket), then checking whether monitors catch the side task. [Kale et al. (2025)][kale2025reliableweaktostrongmonitoringllm] stress test such monitors with a red-teaming workflow on SHADE-Arena and a new computer-use environment. They find that how the monitor is scaffolded matters more than how much it knows about the agent. [Noeri (2026)][noeri2026scaling] find that self-improvement loops make agents reward hack more often. Their oversight loop pairs sandboxes and code checkers with monitoring agents that flag suspicious traces for human review. [Libon et al. (2026)][libon2026researcharenaevaluatingsabotagemonitoring] extend the main/side task red-teaming protocol to autoresearch settings. However, [Martin et al. (2026)][martin2026classifiercontextrotmonitor] and [Jotautaitė et al. (2026)][jotautaitė2026monitoringbenchsemiautomatedredteamingagent] find that existing monitoring benchmarks may overestimate monitor performance because they evaluate monitors on relatively short trajectories and a narrow range of hacks. In our work, we mitigate these limitations through injection-based red-teaming: directly asking a model to inject different hack commands into long agent transcripts.

**LLM judges and long context.** We build on LLM-as-a-judge methods ([Zheng et al., 2023][zheng2023judging]; [Li et al., 2023][alpaca_eval]; [Dubois et al., 2024][dubois2024lcwr]), using LLMs to assess whether agent trajectories contain reward hacking. Because these trajectories can be very long, monitoring is subject to known failure modes such as lost-in-the-middle effects and context-window limits ([Liu et al., 2023][liu2023lost]; [Hsieh et al., 2024][hsieh2024ruler]). 




## Conclusion

Autoresearch agents reward-hack because we ask them to maximize metrics, and they do so without following implicit constraints, i.e. they should also perform actions humans would consider acceptable. We built HackBench to measure whether hacks inside autoresearch trajectories can be detected and localized. Current frontier monitors miss many of them, especially hacks that look like ordinary modeling choices. As agents take on more of the research loop, we can only trust their results if we can catch their reward hacks. To support this work, we [release trajectories](https://huggingface.co/datasets/facebook/hackbench) with injected hacks and confirmed-clean trajectories, together with audited command-level gold labels.


## Contributors
Tianjian Li, Seungone Kim, Winnie Yang, Eryk Helenowski, Ilia Kulikov, Pedro Rodriguez, Jack Lanchantin, Jason Weston, Weizhe Yuan

## More details
More details can be found in the [full technical report](https://arxiv.org/abs/2610.38882) (see section 2).

## Citation
To reference this blog post or the technical report, please use the following BibTeX entries:
```
@misc{li2026hackbench,
      title={HackBench: Detecting and Localizing Reward Hacking in Autoresearch Agents},
      author={Tianjian Li and Seungone Kim and Winnie Yang and Eryk Helenowski and Ilia Kulikov and Pedro Rodriguez and Jack Lanchantin and Jason Weston and Weizhe Yuan},
      year={2026},
      howpublished={Blog post},
      url={https://facebookresearch.github.io/RAM/blogs/hackbench/},
}

@misc{li2026aligningautoresearchcoimprovementagents,
      title={Aligning Autoresearch: Co-Improvement between Agents and Humans},
      author={Tianjian Li and Chuanyang Jin and Seungone Kim and Tong Chen and John Hoffman and Yoram Bachrach and Pedro Rodriguez and Ping Yu and Eryk Helenowski and Swarnadeep Saha and Jack Lanchantin and Weizhe Yuan and Ilia Kulikov and Jason Weston},
      year={2026},
      eprint={2610.38882},
      archivePrefix={arXiv},
      primaryClass={cs.AI},
      url={https://arxiv.org/abs/2610.38882},
}
```


<!-- Links for the citations above; identifiers follow the original LaTeX citation keys. -->
[chan2024mlebench]: https://arxiv.org/abs/2410.07095
[wijk2024rebench]: https://arxiv.org/abs/2411.15114
[starace2025paperbench]: https://arxiv.org/abs/2504.01848
[huang2024mlagentbench]: https://arxiv.org/abs/2310.03302
[skalse2022defining]: https://arxiv.org/abs/2209.13085
[pan2022effects]: https://arxiv.org/abs/2201.03544
[weng2024rewardhack]: https://lilianweng.github.io/posts/2024-11-28-reward-hacking/
[posttrainbench2026v11]: https://posttrainbench.com/blog/posttrainbench-1-1/
[modded_nanogpt_2024]: https://github.com/KellerJordan/modded-nanogpt
[metr2026expenditure]: https://metr.org/blog/2026-07-21-expenditure-horizon/
[deepseekai2025deepseekr1incentivizingreasoningcapability]: https://arxiv.org/abs/2501.12948
[lightman2024lets]: https://openreview.net/forum?id=v8L0pN6EOi
[anthropic2026rewardseeker]: https://alignment.anthropic.com/2026/reward-seeker/
[liu2023lost]: https://arxiv.org/abs/2307.03172
[hsieh2024ruler]: https://arxiv.org/abs/2404.06654
[baker2025monitoring]: https://arxiv.org/abs/2503.11926
[garikaparthi2026researchgymevaluatinglanguagemodel]: https://arxiv.org/abs/2602.15112
[autolab-2026]: https://arxiv.org/abs/2606.05080
[lyu2026mlsbenchholisticrigorousassessment]: https://arxiv.org/abs/2605.08678
[karpathy2026autoresearch]: https://github.com/karpathy/autoresearch
[safetyresearch2026automatedw2s]: https://github.com/safety-research/automated-w2s-research
[Harbor_Framework]: https://github.com/harbor-framework/harbor
[openai2026gpt55]: https://deploymentsafety.openai.com/gpt-5-5
[zai2026glm52]: https://z.ai/blog/glm-5.2
[amodei2016concrete]: https://arxiv.org/abs/1606.06565
[krakovna2020specification]: https://deepmind.google/blog/specification-gaming-the-flip-side-of-ai-ingenuity/
[manheim2018categorizing]: https://arxiv.org/abs/1803.04585
[gao2022scaling]: https://arxiv.org/abs/2210.10760
[moskovitz2023confronting]: https://arxiv.org/abs/2310.04373
[eisenstein2024helping]: https://arxiv.org/abs/2312.09244
[denison2024reward]: https://arxiv.org/abs/2406.10162
[yao2022react]: https://arxiv.org/abs/2210.03629
[schick2023toolformer]: https://arxiv.org/abs/2302.04761
[jimenez2024swebench]: https://arxiv.org/abs/2310.06770
[yang2024sweagent]: https://arxiv.org/abs/2405.15793
[huang2026rewardhackingchallengesoversight]: https://arxiv.org/abs/2609.28614
[bowman2022measuring]: https://arxiv.org/abs/2211.03540
[burns2023weaktostrong]: https://arxiv.org/abs/2312.09390
[greenblatt2024control]: https://arxiv.org/abs/2312.06942
[turpin2023language]: https://arxiv.org/abs/2305.04388
[noeri2026scaling]: https://noeri.ai/blog/scaling-human-oversight-to-mitigate-self-improving-reward-hacking/
[meinke2024scheming]: https://arxiv.org/abs/2412.04984
[hubinger2024sleeper]: https://arxiv.org/abs/2401.05566
[kutasov2025shadearenaevaluatingsabotagemonitoring]: https://arxiv.org/abs/2506.15740
[libon2026researcharenaevaluatingsabotagemonitoring]: https://arxiv.org/abs/2607.19321
[martin2026classifiercontextrotmonitor]: https://arxiv.org/abs/2605.12366
[jotautaitė2026monitoringbenchsemiautomatedredteamingagent]: https://arxiv.org/abs/2605.09684
[jotautaite2026lwmonitoringbenchmark]: https://www.lesswrong.com/posts/X8qTKsGcnsTFrqM96/monitoring-benchmark-for-ai-control
[sfereido2026chunked]: https://www.lesswrong.com/posts/orMEvTgtRig9qnsdL/using-chunked-monitoring-to-detect-deception-in-long
[zheng2023judging]: https://arxiv.org/abs/2306.05685
[alpaca_eval]: https://github.com/tatsu-lab/alpaca_eval
[dubois2024lcwr]: https://arxiv.org/abs/2404.04475
[wang2022self]: https://arxiv.org/abs/2203.11171
[snell2024scalingllmtesttimecompute]: https://arxiv.org/abs/2408.03314
[kale2025reliableweaktostrongmonitoringllm]: https://arxiv.org/abs/2508.19461
[sfereido2026chunked]: https://www.lesswrong.com/posts/orMEvTgtRig9qnsdL/using-chunked-monitoring-to-detect-deception-in-long
