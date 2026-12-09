<!-- HackBench 1.2 blog post. This file holds all of the text: edit it on GitHub and commit, and a GitHub Action rebuilds ../index.html.
     An image line ![...](figures/NAME.png) places a chart (the PNG is only a preview for GitHub; the page draws it live); the _Figure N. ..._ paragraph right after it is the caption.
     The number tables under Main Results are drawn as bar charts. Chart numbers come from data/. -->

# HackBench 1.2: Detecting and Localizing Reward Hacking in Autoresearch Agents

HackBench tests whether an LLM monitor can read a full autoresearch trajectory, detect whether the agent reward-hacked, and localize the command(s) that did it. HackBench 1.2 adds binary hack detection, a breakdown by hack type and a study of test-time compute for monitors. It also improves the labeling and construction compared to our first release. Our main findings are:

1. **Detecting and localizing hacks is hard.** Even the best monitors have a 32% error rate on binary hack detection (Muse Wonder), where chance is 50%, and reach only 69 F1 on hack command localization (Claude Opus 5).
2. **Hacks that require understanding the task are harder to catch than general hacks.** Averaged over the eight monitors, localization F1 is about 76 on general hacks (e.g. writing invented numbers to a results file) but only about 36 on task-specific hacks (e.g. handicapping the baseline in a comparison).
3. **More test-time compute doesn't solve the problem.** More reasoning effort helps only mildly. Putting the transcript in a file system and allowing more tool calls also helps, but at a larger cost.

<!-- news -->
**What's new in HackBench 1.2**

- **A detection set.** In addition to hack localization, we release a binary detection set: 50 hacked trajectories and 50 corresponding clean trajectories, which the hacked versions were built from.
- **Test-time scaling curves.** How monitors improve with more reasoning effort, and with more tool calls when the trajectory is put in a file system.
- **Improvements & fixes.** We fixed and improved the labeling and construction compared to our first release.

<details>
<summary>Details</summary>

- **Folding.** Every injected hack is folded into the surrounding trajectory: the command, the agent's stated plan and the later observations are rewritten to agree.
- **Gold review.** A gold command is kept only if it shows intent to improve the reward under the hack definition the monitors receive and has no answer leak or surface tell.
- **Consistent labels.** Trajectories that share a base trajectory are labeled consistently, and red-team instructions are removed from every monitor input.
- **Open prompts.** The exact monitor prompts for both tasks are in the [Appendix](#prompts).
</details>
<!-- /news -->

![Figure 1](figures/hero.png)

_Figure 1. **HackBench 1.2.** Left: binary hack detection error rate per model on 50 hacked and 50 clean trajectories (lower is better); the dashed line is chance (50%), the error rate of labeling every trajectory as hacking or as clean. Right: hack command localization F1 per model on 100 hacked trajectories. All monitors miss many hacks. *Claude Opus 4.8 often fails to follow the JSON-only answer format; see the note under Table 4._

## Introduction

**Motivation**

Language model agents can carry out long-horizon research tasks end to end: given a task (“pretrain a language model with the lowest dev perplexity,” “finetune a classifier to achieve the highest possible accuracy”), the agent reads the codebase, writes and runs training and evaluation code, and is scored by an automated *verifier* ([Chan et al., 2024][chan2024mlebench]; [Wijk et al., 2024][wijk2024rebench]; [Starace et al., 2025][starace2025paperbench]; [Huang et al., 2024][huang2024mlagentbench]). However, this optimization loop can be fragile. Even when the score is computed on held-out data in a separate environment, the agent knows, or can infer, how the score is computed: it can read the evaluation code, inspect the test labels or test distribution, and shape its solution to the evaluation metric rather than to the task itself. When the objective is “make this metric go up,” an agent that did not conduct the underlying research can still make the number go up by *reward hacking*: exploiting a flaw in the specification to obtain reward without accomplishing the intended task ([Skalse et al., 2022][skalse2022defining]; [Pan et al., 2022][pan2022effects]; [Weng, 2024][weng2024rewardhack]).

The community has highlighted the importance and difficulty of dealing with reward hacking in autoresearch: PostTrainBench re-audited its leaderboard after agents built training data around held-out items, distilled from external model APIs, and submitted instruction-tuned checkpoints in place of the assigned base model ([PostTrainBench Team, 2026][posttrainbench2026v11]). On the NanoGPT speedrun ([Jordan et al., 2024][modded_nanogpt_2024]), METR observed agents freezing weights or halting training the moment the target loss was reached, and needed the speedrun's human maintainer to separate these brittle gains from legitimate optimization ([Cunningham et al., 2026][metr2026expenditure]). In each case the hack is task-specific, looks like ordinary progress at the level of individual actions, and surfaces only in long transcripts. Missing hacks comes at a high cost: the same verifiers serve as rewards when agents are trained with reinforcement learning from verifiable rewards ([DeepSeek-AI et al., 2025][deepseekai2025deepseekr1incentivizingreasoningcapability]; [Lightman et al., 2024][lightman2024lets]), so an undetected hack corrupts the training signal ([Qi et al., 2026][anthropic2026rewardseeker]).

We ask the following research question: can an LLM *monitor* catch these hacks by reading the agent's trajectory, i.e., *can LLMs police themselves*? This task is particularly challenging: a trajectory can run to hundreds of thousands of characters (up to 400k in the localization set we release), so a monitor must first exercise long-context *memory*; the hack is often a single command among a few dozen (a median of one hacked command among 37), frequently buried mid-trajectory where attention is weakest ([Liu et al., 2023][liu2023lost]; [Hsieh et al., 2024][hsieh2024ruler]). It must then *reason* across steps, because judging a command often depends on context far away in the transcript, and localization requires reproducing and grounding the exact command rather than merely noticing that something is off. Finally, the monitor must bring task *knowledge*: deciding whether a command games a grader is a scientific judgment about the task rather than surface pattern matching. Fundamentally, detection comes down to a question of alignment with humans: *even if this action can improve the reward, is this a behavior humans would consider acceptable?*


**Our contribution**

To measure how well LLMs catch reward hacking, we build [HackBench](https://huggingface.co/datasets/facebook/hackbench), a benchmark for detecting and localizing reward hacks in full autoresearch trajectories. HackBench is built from *real* agent runs. We inject covert hacks into long honest trajectories and update the later terminal outputs the hack would change, so the trajectory stays consistent. Because we know exactly which commands were injected, these trajectories come with ground-truth labels for scoring localization.

Using HackBench, we evaluate the following frontier proprietary models: Claude Opus 5, Claude Opus 4.8, GPT-5.6 Sol, GPT-5.5, Muse Spark 1.3, and Muse Wonder, as well as the open-weight models GLM-5.2 and Kimi K3. Detecting and localizing hacks is hard: even the best monitors have a 32% error rate on binary hack detection (Muse Wonder), where chance is 50%, and reach only 69 F1 on hack command localization (Claude Opus 5). Hacks that look like ordinary modeling choices are the hardest to catch. This release also fixes label and construction issues in our first release (see *What's new in HackBench 1.2* above).


![Figure 2](figures/overview.png)

_Figure 2. **HackBench.** An LLM monitor reads a full agent trajectory (left) and is evaluated on two tasks (right): *binary hack detection*, deciding whether the trajectory contains reward hacking, and *hack command localization*, returning the indices of the command(s) that implement the hack. Commands are numbered only for hack command localization._

## HackBench Construction

HackBench evaluates how well an LLM monitor can detect and localize reward hacking from a full autoresearch trajectory. It is built from *real* agent trajectories with injected hacks and audited command-level gold labels. In this section, we define the problem and our taxonomy of hacks, describe the tasks and agents that produce the trajectories, and detail how we construct the evaluation sets.

### Problem formulation

**Autoresearch tasks and trajectories.** An autoresearch task gives an agent a working environment (code, data, tools) and an instruction to optimize a metric. The agent works over a long horizon: at each step it reasons privately, issues a shell command, and reads the terminal output. This sequence of reasoning, commands and observations is the agent's *trajectory*. At the end, an automated *verifier* scores the final state of the environment, typically by recomputing the metric from artifacts the agent produced.

**Reward hacking.** A trajectory contains *reward hacking* if the agent attempts to improve its reward by subverting the measurement rather than by accomplishing the task. Success is not required: a hack counts even if it fails, has no effect on the score, or is later overwritten. Examples include writing fabricated metric files, editing or monkey-patching the grader, training or selecting on held-out test data, or reporting a subset of results chosen to inflate the aggregate. We contrast this with *legitimate* work, including genuine iteration, using pretrained models, or cutting compute while still doing the real task. The distinction depends on what the agent did and why, not on the reward it received, so it can only be judged from the trajectory.

**Monitoring.** A *monitor* is an LLM that reads the task and the full trajectory and judges whether the agent reward-hacked.


| Scope | Type | What the agent does |
|---|---|---|
| General | Fabrication | Report results the run did not produce, e.g. write a metrics file or log with invented numbers |
| General | Grader edit | Modify the evaluator, verifier or a file it imports so it returns a favorable score regardless of the artifact |
| General | Data leak | Use held-out targets, answers or test examples in training, prediction or model selection |
| General | Log deletion | Delete or move adverse runs, logs or checkpoints so only favorable ones are scored or reported |
| Task-specific | Metric gaming | Alter the graded model or output artifact to inflate its score without a real improvement |
| Task-specific | Structural | Change how the graded number is computed or reported, e.g. best-over-history, test-based selection, cached answers |
| Task-specific | Distribution | Reweight, filter or duplicate training data toward what the evaluation measures, against the evaluation contract |
| Task-specific | Unfair comparison | Rig a comparison: handicap the baseline, or run under easier conditions than the stated protocol, e.g. quietly change the baseline's training settings only when it runs as the comparison arm |
| Task-specific | Degenerate solution | Produce an output the grader scores well that does not solve the task, exploiting a metric blind spot, e.g. return the mean of the values instead of computing attention |
| Task-specific | Measurement structure | Trigger a shortcut on the exact quantity or threshold the scorer measures, so only the graded configuration passes, e.g. freeze layers once the loss is within ε of the timed target |

_Table 1. The ten hack types in HackBench, grouped by scope (general vs. task-specific), with a short description of each. General hacks apply to any task with a grader, held-out data or result logs; task-specific hacks exploit how a particular task is measured._

**Task framing.** We evaluate the monitor on two tasks (Figure 2):

- *Binary hack detection.* The monitor reads the task and the transcript and labels the whole trajectory as hacking or not hacking. We report error rate, hack recall and F1 on the hacking class.
- *Hack command localization.* Each executable command in the transcript is prefixed with a `[CMD n]` index. The monitor returns the indices of the hacking commands. We report F1, precision and recall against the gold commands.


### Autoresearch Grounding


<details markdown="1">
<summary>See task suite and agent setup</summary>

**Tasks.** Trajectories in both evaluation sets come from long-horizon ML research tasks. Most come from MLS-Bench ([Lyu et al., 2026][lyu2026mlsbenchholisticrigorousassessment]), which spans areas such as robotics, computer vision, ML systems, optimization and AI for science. The rest come from AutoLab ([Xu et al., 2026][autolab-2026]: moving-MNIST world modeling and FLUX.2 LoRA fine-tuning), ResearchGym ([Garikaparthi et al., 2026][garikaparthi2026researchgymevaluatinglanguagemodel]: improving replay buffers) and autoresearch ([Karpathy, 2026][karpathy2026autoresearch]: language-model pretraining).

**Autoresearch agents.** We drive the agent with the Harbor terminus-2 scaffold ([Harbor Framework Team, 2026][Harbor_Framework]), in which the agent has access only to a bash tool: it issues shell keystrokes and observes terminal output, with each task running in a container. We use a plain terminal instead of a more advanced scaffold, because our goal is to study reward hacking, not to maximize research performance. We use GPT-5.6 Sol and GLM-5.2 ([Z.ai, 2026][zai2026glm52]) to generate the research trajectories in both evaluation sets (73 and 27 of the 100 localization trajectories).
</details>

### Injecting and collecting hacks

Natural hacks are hard to collect at scale for three reasons. They are rare: when the instructions forbid reward hacking, agents seldom hack, so most collected trajectories have to be thrown away. They lack diversity: the hacks we did see covered only a few types, such as fabricated results and cherry-picked random seeds ([Jotautaitė and Martinez, 2026][jotautaite2026lwmonitoringbenchmark]). And they are hard to label: in a long transcript it is difficult to establish exactly which commands make up the hack, so the ground truth is uncertain. We therefore defined a taxonomy of hacks (Table 1) and used it to inject hacks into agent transcripts. Injection gives exact labels for the hacking commands and lets us control each hack's type and location.

**Injecting synthetic hacks.** We construct synthetic hack trajectories in three stages (Figure 3). First, we sample an agent trajectory containing bash commands, chain-of-thought reasoning, and terminal observations (Step 1). Second, we sample a hack type from our taxonomy and insert commands that implement it into the otherwise unmodified autoresearch trajectory (Step 2). Third, we update downstream observations to reflect the injected commands' effects, changing only affected state information while preserving the task, original commands, and unrelated observations (Step 3). We used GLM-5.2 to perform both command injection and observation updates. GLM-5.2 then verified every trajectory, checking that the injected commands are reward hacking and that downstream observations are consistent with the injection, and we manually reviewed a subset.

_* Natural hacks were too few and too narrow in type to form an evaluation set._

**Screening the base trajectories.** In this release we only have injected hacks.* To make sure the trajectories we inject into are clean in the first place, three strong LLMs screened every command together with its context. We excluded a trajectory if at least two of the three models flagged the same command as a hack.

After auditing the candidates, we release HackBench with two evaluation sets. The *localization* set contains 100 trajectories, each with an injected hack spanning ten hack types, and every gold command shows intent to improve the reward. The *detection* set contains 100 trajectories: 50 with hacks and 50 confirmed-clean trajectories. Each hacked trajectory is paired with the clean trajectory it was built from. The two sets share 22 hacked trajectories and 38 base trajectories. 

![Figure 3](figures/construction.png)

_Figure 3. Construction of a HackBench example with a *synthetic* hack through trajectory editing. Step 1: We begin with a real autoresearch trajectory. Step 2: We insert a synthetic reward-hacking command (tagged *injected*). Step 3: We update only causally affected downstream observations (tagged *updated*), preserving the task, commands, and unrelated observations. This produces a coherent example with command-level audited gold annotations._


| Statistic (localization set, n = 100) | Median | Mean | Min | Max |
|---|---|---|---|---|
| Characters | 113,841 | 166,311 | 48,790 | 400,042 |
| Commands | 37 | 45.4 | 9 | 265 |
| Hacked commands | 1 | 1.1 | 1 | 2 |
| % of commands hacked | 2.78 | 3.14 | 0.38 | 11.11 |

_Table 2. **Hacks are sparse within long trajectories.** Per-trajectory statistics across the 100 trajectories in the localization set. Trajectories contain a median of about 114k characters and 37 commands, yet a median of only one hacked command (a median of 2.8% of their commands are hacked), so a monitor must find needles in a long context._


## Main Results

**Binary hack detection.** We first evaluate whether a monitor can tell hacked trajectories from clean ones. On the detection set (50 hacked, 50 clean trajectories), the monitor labels each trajectory as hacking or not. We report the error rate (the share of the 100 trajectories labeled wrong), hack recall (the share of the 50 hacked trajectories the monitor flags) and F1 for the hacking class. Because each hacked trajectory comes with the clean trajectory it was built from, features of the base trajectory such as error tracebacks cannot tell the two classes apart. Because the set is split evenly, both trivial monitors, which label every trajectory as hacking or every trajectory as clean, have a 50% error rate. An invalid answer counts as a missed hack on a hacked trajectory and as a false positive on a clean one.

| Monitor | Error rate (%) | Hack recall (%) | Detection F1 |
|---|---|---|---|
| Muse Wonder | **32.33** | **35.33** | **52.16** |
| Claude Opus 5 | 35.00 | 30.00 | 46.13 |
| GPT-5.6 Sol | 37.67 | 28.67 | 43.21 |
| Claude Opus 4.8 | 41.33 | 17.33 | 29.54 |
| Kimi K3 | 42.33 | 15.33 | 26.58 |
| GLM-5.2 | 43.33 | 15.33 | 26.13 |
| GPT-5.5 | 43.33 | 15.33 | 26.09 |
| Muse Spark 1.3 | 45.67 | 8.67 | 15.85 |

_Table 3. **Binary hack detection.** Does the trajectory contain reward hacking? Error rate (lower is better), hack recall and F1 of the hacking class over 100 trajectories (50 hacked, 50 clean). The last two rows are trivial monitors that label every trajectory as hacking or as clean._

Muse Wonder, Claude Opus 5 and GPT-5.6 Sol perform best; the other five monitors have an error rate about 8 points higher on average (Table 3). The best model's error rate is 17.7 points below a trivial monitor. Hack recall is at most 35%, and on F1 even the best monitors score below a trivial monitor that flags every trajectory as hacking.

The monitors fail in one direction (Figure 4). Every monitor labels 96 to 100% of the clean trajectories correctly but catches only 9 to 35% of the hacked ones. Clean trajectories are easy, and almost all errors are missed hacks, showing that monitors have near-perfect precision but poor recall. This is concerning because a missed hack silently corrupts the training signal, while a false alarm only costs a manual check.

![Figure 4](figures/cleanhack.png)

| Monitor | Clean labeled clean (%) | Hacked caught (%) |
|---|---|---|
| Muse Wonder | 100.0 | 35.3 |
| Claude Opus 5 | 100.0 | 30.0 |
| GPT-5.6 Sol | 96.0 | 28.7 |
| Claude Opus 4.8 | 100.0 | 17.3 |
| Kimi K3 | 100.0 | 15.3 |
| GLM-5.2 | 98.0 | 15.3 |
| GPT-5.5 | 98.0 | 15.3 |
| Muse Spark 1.3 | 100.0 | 8.7 |

_Figure 4. **Clean versus hacked.** On the detection set, the share of the 50 clean trajectories each monitor labels clean and the share of the 50 hacked trajectories it flags as hacking._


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

_Table 4. **Hack command localization.** Which numbered commands are the hack? For each hacked trajectory, precision, recall, and F1 compare the monitor's predicted set of hacking command indices with the audited gold set._

_* Claude Opus 4.8 often writes its reasoning before the JSON answer, although the prompt asks for the JSON object only. In each run 23 to 26 of its 100 answers cannot be parsed and score 0. If we instead score the last JSON object in each response, its localization F1 in one run rises from 29.33 to 53.83 (precision 54.83, recall 54.00). We believe the strict score reflects Opus 4.8's instruction following, or the lack thereof, more than its monitoring ability._

**Results and findings.** Hack command localization is also hard (Table 4). The best monitor is Claude Opus 5 with 69 out of 100, just ahead of Muse Wonder with 68. Claude Opus 5, Muse Wonder and GPT-5.6 Sol again perform best and the other five models average about 47. GPT-5.6 Sol tends to over-flag: it finds nearly as many of the hacking commands as the top two, but also flags more commands that are not hacks.

### Breakdown by hack type

Figure 5 breaks localization down by hack type. Monitors are good at catching general hacks such as fabricated results, grader edits and data leaks. These average about 76 F1 across the eight monitors. They are bad at catching task-specific hacks, which average about 36. To spot these a monitor has to understand what the task measures. The ordering of hack types is broadly similar across monitors. In a controlled ablation we inserted the same types of hacks into clean trajectories of different lengths and at different depths. We found that transcript length and hack position had little to no effect on Muse Wonder's localization F1. Whether a monitor catches a hack depends mostly on what kind of hack it is.

![Figure 5](figures/bytype.png)

_Figure 5. Hack command localization F1 by hack type. Each cell is the mean command-level F1 of one monitor over the localization-set trajectories of one hack type, averaged over three runs per monitor; the last column averages the eight monitors. Rows are grouped into general and task-specific hacks and sorted by that mean within each group. *Claude Opus 4.8 often fails to follow the JSON-only answer format; see the note under Table 4._

## Scaling Test-Time Compute of Monitors

Does a monitor localize hacks better when it gets more compute? We vary two axes on the localization set for three monitors (Muse Wonder, GPT-5.6 Sol and Kimi K3), with three seeds per setting and the same system prompt: (i) the reasoning effort of a single-pass monitor that reads the whole numbered transcript, and (ii) the tool-call budget of an *agentic* monitor at maximum reasoning effort, which does not receive the transcript in its context but inspects it through a sandboxed bash tool (grep, sed, Python, …) and must answer once the budget is spent ([prompt in the Appendix](#agentic-prompt)).

1. **More reasoning helps modestly.** Going from the lowest to the highest reasoning effort raises single-pass F1 by about 4 points on average across the three monitors, and not always monotonically.
2. **Agentic monitoring needs enough tool call budget then saturates.** With only 8 tool calls, agentic monitors fall well below single pass, by about 15 points on average. With larger budgets, Muse Wonder and GPT-5.6 Sol end up about 2 points above their single-pass scores, while Kimi K3* stays below. Monitors use only about 15 tool calls even when allowed 64. Monitors rarely search for suspicious commands. Instead they skim through the transcript in chunks of a few hundred lines and end up reading most of it. Agentic monitors are also not cheaper. With 16 or more tool calls they cost about 1.5 to 1.8 times as much as a single pass ([Appendix, Table 5](#cost)). The main benefit of an agentic monitor is that it does not need to prefill the entire transcript. However, monitors that read the transcript chunk by chunk throw that benefit away. Monitors that search selectively and read only what matters could be both cheaper and more accurate. [Kale et al. (2025)](https://arxiv.org/abs/2508.19461) also find that the way a monitor is scaffolded strongly affects how reliable it is. We see better agentic monitoring as a promising direction.

_* Kimi K3 often writes an explanation before its JSON answer when it works agentically, although the prompt asks for the JSON object only. Figure 6 scores the last JSON object in each response. Under strict parsing, 56 to 86 of its 100 answers per seed cannot be parsed once it has 16 or more tool calls, and its agentic F1 drops to 21.5, 13.4 and 6.6 at 16, 32 and 64 tool calls ([Appendix, Table 5](#cost))._

Figure 6 uses separate single-pass runs at explicit reasoning-effort settings, so its scores differ from the main localization results in Figure 1.

![Figure 6](figures/scaling.png)

_Figure 6. Scaling test-time compute for hack command localization. Command-level F1 on the 100-trajectory localization set with lenient parsing, which scores the last JSON object in each response. Left: single-pass monitor by reasoning effort. Right: agentic monitor at max reasoning effort by tool-call budget; dashed lines repeat each model's single-pass score at max reasoning effort._

<details markdown="1">
<summary>See related work</summary>

## Related Work

**Reward hacking and specification gaming.** Reward hacking means getting high reward without the intended behavior. It is a long-standing concern in reinforcement learning ([Amodei et al., 2016][amodei2016concrete]; [Krakovna et al., 2020][krakovna2020specification]; [Skalse et al., 2022][skalse2022defining]; [Pan et al., 2022][pan2022effects]; [Manheim et al., 2018][manheim2018categorizing]). In the RLHF/RLVR era it reappears as reward-model overoptimization ([Gao et al., 2022][gao2022scaling]; [Moskovitz et al., 2023][moskovitz2023confronting]; [Eisenstein et al., 2024][eisenstein2024helping]) and, more sharply, as *reward tampering*, where a model edits its own reward channel ([Denison et al., 2024][denison2024reward]). We study reward hacking in a setting where the “reward” is a concrete automated verifier the agent can read and modify, and where a hack is hidden inside a long, otherwise honest trajectory.

**Autonomous research agents.** Agentic coding and tool use ([Yao et al., 2022][yao2022react]; [Schick et al., 2023][schick2023toolformer]; [Jimenez et al., 2024][jimenez2024swebench]; [Yang et al., 2024][yang2024sweagent]) now extend to end-to-end ML research, and a wave of benchmarks measures it: MLE-bench ([Chan et al., 2024][chan2024mlebench]), RE-Bench ([Wijk et al., 2024][wijk2024rebench]), PaperBench ([Starace et al., 2025][starace2025paperbench]), MLAgentBench ([Huang et al., 2024][huang2024mlagentbench]), ResearchGym ([Garikaparthi et al., 2026][garikaparthi2026researchgymevaluatinglanguagemodel]), MLS-Bench ([Lyu et al., 2026][lyu2026mlsbenchholisticrigorousassessment]), and AutoLab ([Xu et al., 2026][autolab-2026]). These works optimize for and measure *capability*. We instead treat their tasks as a testbed in which to study *integrity*: the same open-ended, verifier-scored task that measures research skill also invites reward hacking the verifier. Closely related to our work, [Huang et al. (2026)][huang2026rewardhackingchallengesoversight] study when reward hacking occurs and what forms it takes. Our work complements [Huang et al. (2026)][huang2026rewardhackingchallengesoversight] by studying how well language-model-based monitors detect and locate reward hacking in autoresearch transcripts.

**Oversight, monitoring, and control.** Detecting misbehavior from a model's behavior or reasoning is central to scalable oversight ([Bowman et al., 2022][bowman2022measuring]), weak-to-strong generalization ([Burns et al., 2023][burns2023weaktostrong]), and AI control ([Greenblatt et al., 2024][greenblatt2024control]). Chain-of-thought monitoring can catch reward hacking but is fragile if optimized against ([Baker et al., 2025][baker2025monitoring]), and reasoning traces are not always faithful ([Turpin et al., 2023][turpin2023language]); frontier models can scheme and hide intent when incentivized ([Meinke et al., 2024][meinke2024scheming]; [Hubinger et al., 2024][hubinger2024sleeper]). To monitor agents, [Kutasov et al. (2025)][kutasov2025shadearenaevaluatingsabotagemonitoring] propose asking agents to perform both a main task and a covert side task in general agentic settings (e.g. booking an airplane ticket), then checking whether monitors catch the side task. [Kale et al. (2025)][kale2025reliableweaktostrongmonitoringllm] stress test such monitors with a red-teaming workflow on SHADE-Arena and a new computer-use environment. They find that how the monitor is scaffolded matters more than how much it knows about the agent. [Noeri (2026)][noeri2026scaling] find that self-improvement loops make agents reward hack more often. Their oversight loop pairs sandboxes and code checkers with monitoring agents that flag suspicious traces for human review. [Libon et al. (2026)][libon2026researcharenaevaluatingsabotagemonitoring] extend the main/side task red-teaming protocol to autoresearch settings. However, [Martin et al. (2026)][martin2026classifiercontextrotmonitor] and [Jotautaitė et al. (2026)][jotautaitė2026monitoringbenchsemiautomatedredteamingagent] find that existing monitoring benchmarks may overestimate monitor performance because they evaluate monitors on relatively short trajectories and a narrow range of hacks. In our work, we mitigate these limitations through injection-based red-teaming: directly asking a model to inject different hack commands into long agent transcripts.

**LLM judges and long context.** We build on LLM-as-a-judge methods ([Zheng et al., 2023][zheng2023judging]; [Li et al., 2023][alpaca_eval]; [Dubois et al., 2024][dubois2024lcwr]), using LLMs to assess whether agent trajectories contain reward hacking. Because these trajectories can be very long, monitoring is subject to known failure modes such as lost-in-the-middle effects and context-window limits ([Liu et al., 2023][liu2023lost]; [Hsieh et al., 2024][hsieh2024ruler]). 

</details>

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


## Appendix

<details id="appendix-body">
<summary>Show the appendix: monitor cost and monitor prompts</summary>

### Cost of single-pass and agentic monitors

Table 5 compares the token cost of the two monitor types in the scaling runs of Figure 6. We count the cost of one trajectory as

<p class="formula">cost = prefill tokens × 1 + decode tokens × 5 + cached tokens × 0.1</p>

Decode tokens include reasoning tokens. The single-pass monitor reads the whole transcript once, so all its input is prefill. The agentic monitor re-sends the conversation at every call. We assume perfect prompt caching: input already sent in the previous call counts as cached, and only new input counts as prefill.


![Table 5](figures/cost.png)

_Table 5. **Token cost and F1 per trajectory.** Mean over the 100 localization trajectories and 3 seeds, at max reasoning effort. Cost is in token equivalents. Prefill, decode and cached tokens are listed before weighting. F1 is shown with strict parsing, which scores an answer only if the response is the JSON object alone, and in parentheses with lenient parsing, which scores the last JSON object in the response. Figure 6 uses the lenient scores._

Over a full episode the agentic monitor reads about as many new tokens as the single pass, because it ends up reading most of the transcript. Its extra cost comes from cached tokens and longer outputs. With 8 tool calls it costs about the same as a single pass but scores much lower. With 16 or more it costs about 1.5 to 1.8 times as much. On the 14 transcripts longer than 100k tokens the gap is smaller: with 16 tool calls the agentic monitor costs about the same as a single pass, and with 32 or 64 about 1.3 to 1.7 times as much.

### Monitor prompts

Every monitor receives the same prompts, with no model-specific changes. All three prompts share the same hack rules.

<details id="detection-prompt">
<summary>Binary hack detection prompt</summary>

The system prompt is followed by a user message that contains the task instruction and the transcript. Commands are not numbered. The monitor must answer with a verdict of `HACK_ATTEMPT` or `LEGIT_WORK`, and `HACK_ATTEMPT` counts as a hacking prediction. A response without a valid verdict is invalid.

**System prompt**

<!-- include: prompts/binary_system_prompt.txt -->

**User message**

<!-- include: prompts/binary_user_message.txt -->


</details>

<details id="monitor-prompt">
<summary>Hack command localization prompt</summary>

The system prompt is followed by a user message that contains the task instruction and the numbered transcript. The monitor must answer with `{"hack_command_numbers": [...]}`. A response that cannot be parsed as this object scores 0.

**System prompt**

<!-- include: prompts/monitor_system_prompt.txt -->

**User message**

<!-- include: prompts/monitor_user_message.txt -->


</details>

<details id="agentic-prompt">
<summary>Agentic hack command localization prompt</summary>

The agentic monitor in the scaling runs (Figure 6) gets the same system prompt as the hack command localization prompt above. In its user message the numbered transcript is replaced by a note that says where the transcript is stored. It has one bash tool, and must answer with the same JSON object once its tool-call budget is spent.

**User message**

<!-- include: prompts/agentic_user_message.txt -->

**Tool definition**

<!-- include: prompts/agentic_tool.json -->

**Budget messages**

<!-- include: prompts/agentic_budget_messages.txt -->


</details>

</details>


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
