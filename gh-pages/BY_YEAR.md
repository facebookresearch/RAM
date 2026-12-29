---
title: "Projects by year"
permalink: /by-year/
---
<!-- AUTO-GENERATED from projects/projects.yaml by projects/generate_readme.py. Do not edit by hand: edit projects/projects.yaml and re-run the script. -->
# RAM team @ Meta AI

**View by:** [📂 Topic](BY_TOPIC.md) &nbsp;\|&nbsp; 📅 **Year**

Here we list projects undertaken in the RAM framework that are shared publicly, either in the
form of papers, public tasks and/or shared model code. Some of the projects are housed in the
[RAM repo](https://github.com/facebookresearch/RAM/tree/main/projects), others are maintained
via external websites.

**Jump to:** [2026](#2026) (21) · [2025](#2025) (30) · [2024](#2024) (20) · [2023](#2023) (9)

## 2026

- **AutoClimb** [[blog]](https://facebookresearch.github.io/RAM/blogs/autoclimb/)
  <em>Long-horizon agents improve their own rubric-based RL rewards from experience, boosting performance on coding, computer-use and auto post-training tasks.</em> <sub>[Autoresearch & Co-Improvement](BY_TOPIC.md#autoresearch--co-improvement) · [Agents](BY_TOPIC.md#agents) · [Reward Models & Evaluation](BY_TOPIC.md#reward-models--evaluation)</sub>

- **TastyBench** [[blog]](https://facebookresearch.github.io/RAM/blogs/tastybench/) [[dataset]](https://huggingface.co/datasets/facebook/TastyBench)
  <em>Evaluates how well AI models select and generate research ideas by implementing them with a fixed pipeline and measuring the results.</em> <sub>[Autoresearch & Co-Improvement](BY_TOPIC.md#autoresearch--co-improvement) · [Reward Models & Evaluation](BY_TOPIC.md#reward-models--evaluation)</sub>

- **Self-Improving Memory** [[blog]](https://facebookresearch.github.io/RAM/blogs/self_improving_memory/) [[tweet]](https://x.com/jaseweston/status/2122691693543817397)
  <em>The model discovers its own memory skills via meta-optimization, then distills them into its weights.</em> <sub>[Memory & Architectures](BY_TOPIC.md#memory--architectures) · [Agents](BY_TOPIC.md#agents)</sub>

- **Self-Improving Post-Thinking** [[paper]](https://arxiv.org/abs/2601.21343) [[blog]](https://facebookresearch.github.io/RAM/blogs/post_thinking/) [[tweet]](https://x.com/jaseweston/status/2119885922699546932)
  <em>Teaches models to judge the safety, correctness and confidence of their own generations after answering.</em> <sub>[Pre- and Mid-Training](BY_TOPIC.md#pre--and-mid-training)</sub>

- **Aligning Autoresearch** [[paper]](https://arxiv.org/abs/2610.38882) [[tweet]](https://x.com/jaseweston/status/2115992445930311714)
  <em>Humans & AI are better together: studies the human role in autoresearch, and how to evaluate & train aligned co-research agents.</em> <sub>[Autoresearch & Co-Improvement](BY_TOPIC.md#autoresearch--co-improvement) · [Agents](BY_TOPIC.md#agents)</sub>

- **HackBench** [[paper]](https://arxiv.org/abs/2610.38882) [[blog]](https://facebookresearch.github.io/RAM/blogs/hackbench/) [[dataset]](https://huggingface.co/datasets/facebook/hackbench) [[tweet]](https://x.com/jaseweston/status/2114709989826953719)
  <em>Benchmark for detecting & localizing reward hacking in autoresearch agents; frontier models fail.</em> <sub>[Reward Models & Evaluation](BY_TOPIC.md#reward-models--evaluation) · [Autoresearch & Co-Improvement](BY_TOPIC.md#autoresearch--co-improvement)</sub>

- **Self-Direction** [[paper]](https://arxiv.org/abs/2610.31846) [[project]](https://self-direction.github.io/)
  <em>Agents turn each mistake into a small LoRA skill, so lessons from failures persist and get reused.</em> <sub>[Memory & Architectures](BY_TOPIC.md#memory--architectures) · [Agents](BY_TOPIC.md#agents)</sub>

- **AutoInteract** [[paper]](https://arxiv.org/abs/2610.38882) [[blog]](https://facebookresearch.github.io/RAM/blogs/autointeract/) [[tweet]](https://x.com/jaseweston/status/2108176858520924594)
  <em>Trains AIs to be better collaborators via RL with simulated humans in challenging multi-turn interactions.</em> <sub>[Autoresearch & Co-Improvement](BY_TOPIC.md#autoresearch--co-improvement) · [Agents](BY_TOPIC.md#agents) · [(Self-)Alignment](BY_TOPIC.md#self-alignment)</sub>

- **Agent Plasticity** [[paper]](https://arxiv.org/abs/2610.08902)
  <em>Measures how efficiently agents turn experience into held-out gains; frontier models show sharply different trajectories.</em> <sub>[Agents](BY_TOPIC.md#agents) · [Autoresearch & Co-Improvement](BY_TOPIC.md#autoresearch--co-improvement) · [Reward Models & Evaluation](BY_TOPIC.md#reward-models--evaluation)</sub>

- **GitSwarm** [[paper]](https://arxiv.org/abs/2610.04862)
  <em>Agents build on each other's work in a shared Git repo so inference compounds; solves all 30 IMOProofBench-Advanced problems.</em> <sub>[Agents](BY_TOPIC.md#agents) · [Autoresearch & Co-Improvement](BY_TOPIC.md#autoresearch--co-improvement) · [Reasoning](BY_TOPIC.md#reasoning)</sub>

- **AutoBenchmark** [[paper]](https://arxiv.org/abs/2610.38882) [[blog]](https://facebookresearch.github.io/RAM/blogs/autobench/) [[tweet]](https://x.com/jaseweston/status/2105305463784935791)
  <em>Agents create benchmarks automatically; human-agent collaboration gives big wins, especially in ideation.</em> <sub>[Autoresearch & Co-Improvement](BY_TOPIC.md#autoresearch--co-improvement) · [Reward Models & Evaluation](BY_TOPIC.md#reward-models--evaluation)</sub>

- **Thinking Before Thinking** [[paper]](https://arxiv.org/abs/2609.38147)
  <em>Agentic meta-reasoning: a controller decides what work to build on, explore or stop, beating direct control on long runs.</em> <sub>[Agents](BY_TOPIC.md#agents) · [Reasoning](BY_TOPIC.md#reasoning)</sub>

- **Unslopping AI** [[paper]](https://arxiv.org/abs/2610.38882) [[blog]](https://facebookresearch.github.io/RAM/blogs/unslop/) [[tweet]](https://x.com/jaseweston/status/2104564368792854860)
  <em>Removes AI slop via RL with rubrics learned from the gap between expert human and model writing (RL-XAR).</em> <sub>[(Self-)Alignment](BY_TOPIC.md#self-alignment) · [Reward Models & Evaluation](BY_TOPIC.md#reward-models--evaluation) · [Autoresearch & Co-Improvement](BY_TOPIC.md#autoresearch--co-improvement)</sub>

- **AI Research Preference Models** [[paper]](https://arxiv.org/abs/2608.13940)
  <em>Predicts which candidate solutions are most promising before running them, so AI research agents spend compute better.</em> <sub>[Autoresearch & Co-Improvement](BY_TOPIC.md#autoresearch--co-improvement) · [Reward Models & Evaluation](BY_TOPIC.md#reward-models--evaluation)</sub>

- **Autodata** [[paper]](https://arxiv.org/abs/2606.25996) [[blog]](https://facebookresearch.github.io/RAM/blogs/autodata/) [[tweet]](https://x.com/jaseweston/status/2070117091521204521)
  <em>An agentic data scientist that creates high quality data, converting inference compute into better training.</em> <sub>[Synthetic Data](BY_TOPIC.md#synthetic-data) · [Autoresearch & Co-Improvement](BY_TOPIC.md#autoresearch--co-improvement)</sub>

- **Principia** [[paper]](https://arxiv.org/abs/2603.18886) [[blog]](https://facebookresearch.github.io/RAM/blogs/principia) [[tweet]](https://x.com/jaseweston/status/2040062089725645039)
  <em>Reasoning over Mathematical Objects.</em> <sub>[Reasoning](BY_TOPIC.md#reasoning)</sub>

- **ParaGator** [[paper]](https://arxiv.org/abs/2603.18886) [[blog]](https://facebookresearch.github.io/RAM/blogs/paragator/) [[tweet]](https://x.com/jaseweston/status/2038609971160424748)
  <em>Train generation with pass@k, and aggregation with pass@1 on-policy, end-to-end for better results.</em> <sub>[Reasoning](BY_TOPIC.md#reasoning)</sub>

- **RLLM** [[paper]](https://arxiv.org/abs/2603.18886) [[blog]](https://facebookresearch.github.io/RAM/blogs/rllm/) [[tweet]](https://x.com/jaseweston/status/2036119252214620513)
  <em>Unified Post-Training via On-Policy-Trained LM-as-RM.</em> <sub>[Reward Models & Evaluation](BY_TOPIC.md#reward-models--evaluation)</sub>

- **CharacterFlywheel** [[paper]](https://arxiv.org/abs/2603.01973)
  <em>Continual learning in production (with humans-in-the-loop).</em> <sub>[(Self-)Alignment](BY_TOPIC.md#self-alignment)</sub>

- **Thinking Mid-training: RL of Interleaved Reasoning** [[paper]](https://arxiv.org/abs/2601.21343) [[blog]](https://facebookresearch.github.io/RAM/blogs/thinking_midtraining/) [[tweet]](https://x.com/jaseweston/status/2041864833214095484)
  <em>An intermediate SFT+RL mid-training phase to teach models how to think.</em> <sub>[Pre- and Mid-Training](BY_TOPIC.md#pre--and-mid-training)</sub>

- **Self-Improving Pretraining** [[paper]](https://arxiv.org/abs/2601.21343)
  <em>Uses a strong post-trained model to rewrite pretraining data & judge rollouts, building in safety, factuality & quality early.</em> <sub>[Pre- and Mid-Training](BY_TOPIC.md#pre--and-mid-training)</sub>

## 2025

- **AI & Human Co-Improvement** [[paper]](https://arxiv.org/abs/2512.05356) [[tweet]](https://x.com/jaseweston/status/1996773506114101473)
  <em>Position paper: rather than self-improving AI alone, target human-AI co-improvement as the path to safer co-superintelligence.</em> <sub>[Autoresearch & Co-Improvement](BY_TOPIC.md#autoresearch--co-improvement) · [Surveys & Position Papers](BY_TOPIC.md#surveys--position-papers)</sub>

- **Experience Synthesis** [[paper]](https://arxiv.org/abs/2511.03773) [[tweets]](https://x.com/jaseweston/status/1986613046047846569)
  <em>Scaling training environments for RL by simulating them with reasoning LLMs.</em> <sub>[Agents](BY_TOPIC.md#agents)</sub>

- **RAM 2 Workshop at COLM 2025** [[website]](https://facebookresearch.github.io/RAM/workshop/COLM_2025/)
  <em>Reasoning, Attention & Memory – 10 Years On: a retrospective on the decade since the first RAM workshop (NeurIPS 2015), and new directions for the next.</em> <sub>[Reasoning](BY_TOPIC.md#reasoning) · [Memory & Architectures](BY_TOPIC.md#memory--architectures)</sub>

- **RESTRAIN** [[paper]](https://arxiv.org/abs/2510.02172) [[tweets]](https://x.com/jaseweston/status/1974000962219225271)
  <em>Self-training RL method that improves over other label-free / test-time training methods.</em> <sub>[Reasoning](BY_TOPIC.md#reasoning)</sub>

- **HERO** [[paper]](https://arxiv.org/abs/2510.07242) [[tweets]](https://x.com/jaseweston/status/1977756142571864539)
  <em>Combines sparse verifiable and dense RMs into a hybrid reward to give better results.</em> <sub>[Reward Models & Evaluation](BY_TOPIC.md#reward-models--evaluation)</sub>

- **Early Experience** [[paper]](https://arxiv.org/abs/2510.08558) [[tweets]](https://x.com/jaseweston/status/1979179944258265358)
  <em>SFT is sparse; RL on long-horizons is hard. EE provides new mid-training signals that help.</em> <sub>[Agents](BY_TOPIC.md#agents)</sub>

- **SPICE** [[paper]](https://arxiv.org/abs/2510.24684) [[tweets]](https://x.com/jaseweston/status/1983343787465150814)
  <em>Challenger creates tasks grounded on documents, Reasoner solves them in self-play, both trained by RL.</em> <sub>[Synthetic Data](BY_TOPIC.md#synthetic-data) · [(Self-)Alignment](BY_TOPIC.md#self-alignment)</sub>

- **WaltzRL** [[paper]](https://arxiv.org/abs/2510.08240) [[tweets]](https://x.com/jaseweston/status/1978185306999341256)
  <em>Method to improve safety alignment through multi-agent RL.</em> <sub>[(Self-)Alignment](BY_TOPIC.md#self-alignment)</sub>

- **AggLM** [[paper]](https://arxiv.org/abs/2509.06870) [[tweets]](https://x.com/jaseweston/status/1965233976949543194)
  <em>Uses RL to train an LLM solution aggregator, with strong results.</em> <sub>[Reasoning](BY_TOPIC.md#reasoning)</sub>

- **DARLING** [[paper]](https://arxiv.org/abs/2509.02534)
  <em>Method to optimize quality+diversity reward to give gains on each over conventional GRPO RL.</em> <sub>[Reward Models & Evaluation](BY_TOPIC.md#reward-models--evaluation) · [(Self-)Alignment](BY_TOPIC.md#self-alignment)</sub>

- **RLHI** [[paper]](https://x.com/jaseweston/status/1972851921255051489) [[tweets]](https://x.com/jaseweston/status/1972851921255051489)
  <em>Method to RL train from organic Human Interaction (aka RLHI) which helps.</em> <sub>[(Self-)Alignment](BY_TOPIC.md#self-alignment)</sub>

- **Stochastic activations** [[paper]](https://arxiv.org/abs/2509.22358) [[tweets]](https://x.com/jaseweston/status/1972649914233389062)
  <em>Select between several non-linear functions in the feed-forward layers of an LLM.</em> <sub>[Memory & Architectures](BY_TOPIC.md#memory--architectures)</sub>

- **StepWiser** [[paper]](https://arxiv.org/abs/2508.19229)
  <em>Stepwise Generative Judge trained with RL. SOTA on ProcessBench; gains when used at train/test time.</em> <sub>[Reasoning](BY_TOPIC.md#reasoning) · [Reward Models & Evaluation](BY_TOPIC.md#reward-models--evaluation)</sub>

- **OptimalThinkingBench** [[project]](https://github.com/facebookresearch/RAM/tree/main/projects/otb) [[paper]](https://arxiv.org/abs/2508.13141)
  <em>New benchmark measuring overthinking & underthinking of LLMs.</em> <sub>[Reasoning](BY_TOPIC.md#reasoning)</sub>

- **Reasoning for Factuality** [[paper]](https://www.arxiv.org/abs/2508.05618)
  <em>Shows how to learn CoTs that improve factuality via a new reward function.</em> <sub>[Reasoning](BY_TOPIC.md#reasoning) · [Reward Models & Evaluation](BY_TOPIC.md#reward-models--evaluation)</sub>

- **ASTRO** [[paper]](https://arxiv.org/abs/2507.00417)
  <em>Teaching LLMs to reason by reflecting and backtracking in-context.</em> <sub>[Reasoning](BY_TOPIC.md#reasoning)</sub>

- **NaturalThoughts** [[paper]](https://arxiv.org/abs/2507.01921)
  <em>Creates better CoT distillation emphasizing difficult and diverse reasoning.</em> <sub>[Reasoning](BY_TOPIC.md#reasoning)</sub>

- **CoT-Self-Instruct** [[paper]](https://arxiv.org/abs/2507.23751)
  <em>Create synthetic data using reasoning followed by filtering for high quality, for large gains.</em> <sub>[Synthetic Data](BY_TOPIC.md#synthetic-data)</sub>

- **Bridging Online and Offline RL** [[paper]](https://arxiv.org/abs/2506.21495)
  <em>Mix verifiable & non-verifiable tasks, comparing semi-online DPO & GRPO (similar results).</em> <sub>[Reasoning](BY_TOPIC.md#reasoning) · [(Self-)Alignment](BY_TOPIC.md#self-alignment)</sub>

- **Self-Challenging LLM Agents** [[paper]](https://arxiv.org/abs/2506.01716)
  <em>LLM creates own challenging agentic tool-use tasks, resulting in better agentic performance.</em> <sub>[Agents](BY_TOPIC.md#agents) · [Synthetic Data](BY_TOPIC.md#synthetic-data) · [(Self-)Alignment](BY_TOPIC.md#self-alignment)</sub>

- **Recycling the Web** [[paper]](https://arxiv.org/abs/2506.04689)
  <em>A method to create more high quality pretraining data via rewriting low quality documents.</em> <sub>[Pre- and Mid-Training](BY_TOPIC.md#pre--and-mid-training) · [Synthetic Data](BY_TOPIC.md#synthetic-data)</sub>

- **J1** [[paper]](https://arxiv.org/abs/2505.10320)
  <em>Learns CoTs for LLM-as-a-Judge via GRPO, outperforms EvalPlanner & Distilled R1 models at 8B and 70B scale.</em> <sub>[Reward Models & Evaluation](BY_TOPIC.md#reward-models--evaluation)</sub>

- **Multi-token attention** [[project]](https://github.com/facebookresearch/RAM/tree/main/projects/mta) [[paper]](https://arxiv.org/abs/2504.00927)
  <em>Attention mechanism that can focus on multiple tokens simultaneously.</em> <sub>[Memory & Architectures](BY_TOPIC.md#memory--architectures)</sub>

- **SWEET-RL** [[project]](https://github.com/facebookresearch/sweet_rl)
  <em>Training Multi-Turn LLM Agents on Collaborative Reasoning Tasks.</em> <sub>[Reasoning](BY_TOPIC.md#reasoning) · [Agents](BY_TOPIC.md#agents)</sub>

- **NaturalReasoning: Reasoning in the Wild with 2.8M Challenging Questions** [[paper]](https://arxiv.org/abs/2502.13124)
  <em>Scaling reasoning capabilities with diverse and high-quality questions.</em> <sub>[Synthetic Data](BY_TOPIC.md#synthetic-data)</sub>

- **Solve & Verify** [[paper]](https://arxiv.org/abs/2502.14948)
  <em>A self-play framework for LLMs to learn how to code by writing code & unit tests.</em> <sub>[(Self-)Alignment](BY_TOPIC.md#self-alignment)</sub>

- **An Overview of LLMs for Statisticians** [[paper]](https://arxiv.org/abs/2502.17814)
  <em>Survey (in The American Statistician) of where statistics can make LLMs more trustworthy, e.g. uncertainty quantification.</em> <sub>[Surveys & Position Papers](BY_TOPIC.md#surveys--position-papers)</sub>

- **Eval-Planner** [[paper]](https://arxiv.org/abs/2501.18099)
  <em>Learning powerful plan+execution CoTs for LLM-as-a-Judge critics, SOTA on RewardBench.</em> <sub>[Reward Models & Evaluation](BY_TOPIC.md#reward-models--evaluation)</sub>

- **RIP** [[paper]](https://arxiv.org/abs/2501.18578)
  <em>A method to *curate* high quality data, or *create* high quality synthetic data. Gives large improvements.</em> <sub>[Synthetic Data](BY_TOPIC.md#synthetic-data) · [(Self-)Alignment](BY_TOPIC.md#self-alignment)</sub>

- **Diversity Preference Optimization** [[paper]](https://arxiv.org/abs/2501.18101)
  <em>SOTA LLMs have model collapse. DivPO training improves diversity with similar quality.</em> <sub>[(Self-)Alignment](BY_TOPIC.md#self-alignment)</sub>

## 2024

- **Coconut (Continuous Chain-of-Thought)** [[project]](https://github.com/facebookresearch/coconut)
  <em>Training LLMs to reason in continuous latent space (rather than using language).</em> <sub>[Reasoning](BY_TOPIC.md#reasoning)</sub>

- **Byte Latent Transformer** [[paper]](https://arxiv.org/abs/2412.09871)
  <em>New Byte-level LLM architecture that matches tokenization-based LLM performance at scale.</em> <sub>[Memory & Architectures](BY_TOPIC.md#memory--architectures)</sub>

- **Self-Consistency Preference Optimization** [[paper]](https://arxiv.org/abs/2411.04109)
  <em>Self-training without human labels that matches supervised training performance.</em> <sub>[(Self-)Alignment](BY_TOPIC.md#self-alignment)</sub>

- **Adaptive Decoding via Latent Preference Optimization** [[paper]](https://arxiv.org/abs/2411.09661)
  <em>New layer that selects decoding params automatically *per token*.</em> <sub>[Memory & Architectures](BY_TOPIC.md#memory--architectures)</sub>

- **Thinking LLMs** [[paper]](https://arxiv.org/abs/2410.10630)
  <em>Train LLMs to write down their internal thoughts before responding to general instructions (non-verifiable tasks).</em> <sub>[Reasoning](BY_TOPIC.md#reasoning) · [(Self-)Alignment](BY_TOPIC.md#self-alignment)</sub>

- **Backtracking Improves Generation Safety** [[paper]](https://arxiv.org/abs/2409.14586)
  <em>Trains LLMs to generate a RESET token if the partial-generation is bad.</em> <sub>[Reasoning](BY_TOPIC.md#reasoning)</sub>

- **Source2Synth** [[paper]](https://arxiv.org/abs/2409.08239)
  <em>Generating synthetic data from real sources to improve LLMs on complex reasoning tasks.</em> <sub>[Synthetic Data](BY_TOPIC.md#synthetic-data)</sub>

- **Self-Taught Evaluators** [[project]](https://github.com/facebookresearch/RAM/tree/main/projects/self_taught_evaluator)
  <em>Improving LLM-as-a-Judge using iteratively generated synthetic data only (no human annotation).</em> <sub>[Reward Models & Evaluation](BY_TOPIC.md#reward-models--evaluation)</sub>

- **Instruction Back-and-Forth Translation** [[paper]](https://arxiv.org/abs/2408.04614)
  <em>Improves Instruction Backtranslation by rewriting the web document.</em> <sub>[Synthetic Data](BY_TOPIC.md#synthetic-data) · [(Self-)Alignment](BY_TOPIC.md#self-alignment)</sub>

- **System 2 Distillation** [[paper]](https://arxiv.org/abs/2407.06023)
  <em>Distilling reasoning traces (System 2) back into the Transformer (System 1).</em> <sub>[Reasoning](BY_TOPIC.md#reasoning)</sub>

- **Meta-Rewarding LLMs** [[paper]](https://arxiv.org/abs/2407.19594)
  <em>LLMs that can judge their own judgments to self-improve both acting & evaluating actions.</em> <sub>[(Self-)Alignment](BY_TOPIC.md#self-alignment)</sub>

- **From decoding to meta-generation** [[paper]](https://arxiv.org/abs/2406.16838)
  <em>Survey paper on reasoning methods.</em> <sub>[Reasoning](BY_TOPIC.md#reasoning) · [Surveys & Position Papers](BY_TOPIC.md#surveys--position-papers)</sub>

- **Length Following** [[project]](https://github.com/facebookresearch/RAM/tree/main/projects/length_instruct)
  <em>Method to make LLMs follow length instructions much better & remove length bias in evaluations.</em> <sub>[(Self-)Alignment](BY_TOPIC.md#self-alignment)</sub>

- **Contextual Position Encoding** [[project]](https://github.com/facebookresearch/RAM/tree/main/projects/cope)
  <em>New attention mechanism that fixes problems in copying & counting for Transformers.</em> <sub>[Memory & Architectures](BY_TOPIC.md#memory--architectures)</sub>

- **Iterative Reasoning Preference Optimization** [[paper]](https://arxiv.org/abs/2404.19733)
  <em>Shows how to use iterative DPO to train CoTs on verifiable reasoning tasks.</em> <sub>[Reasoning](BY_TOPIC.md#reasoning) · [(Self-)Alignment](BY_TOPIC.md#self-alignment)</sub>

- **Reverse Training** [[paper]](https://arxiv.org/abs/2403.13799)
  <em>Method for pretraining that helps the reversal curse & improves performance.</em> <sub>[Memory & Architectures](BY_TOPIC.md#memory--architectures)</sub>

- **Branch-Train-MiX** [[paper]](https://arxiv.org/abs/2403.07816)
  <em>Novel MoE architecture that is very efficient during training.</em> <sub>[Memory & Architectures](BY_TOPIC.md#memory--architectures)</sub>

- **Beyond A\*** [[paper]](https://arxiv.org/abs/2402.14083)
  <em>Better Planning with Transformers via Search Dynamics Bootstrapping.</em> <sub>[Reasoning](BY_TOPIC.md#reasoning)</sub>

- **ToolVerifier** [[paper]](https://arxiv.org/abs/2402.14158)
  <em>Generalization to New Tools via Self-Verification.</em> <sub>[Reasoning](BY_TOPIC.md#reasoning) · [Agents](BY_TOPIC.md#agents) · [Synthetic Data](BY_TOPIC.md#synthetic-data)</sub>

- **Self-Rewarding LLMs** [[paper]](https://arxiv.org/abs/2401.10020)
  <em>Shows LLMs can judge themselves to self-improve without human feedback.</em> <sub>[Reward Models & Evaluation](BY_TOPIC.md#reward-models--evaluation) · [(Self-)Alignment](BY_TOPIC.md#self-alignment)</sub>

## 2023

- **Iterative DPO & Cringe Loss** [[paper]](https://arxiv.org/abs/2312.16682)
  <em>Shows iterative learning improves alignment.</em> <sub>[(Self-)Alignment](BY_TOPIC.md#self-alignment)</sub>

- **System 2 Attention** [[paper]](https://arxiv.org/abs/2311.11829)
  <em>Make LLM plan what it attends to as a generative process, decreasing bias & increasing factuality.</em> <sub>[Reasoning](BY_TOPIC.md#reasoning)</sub>

- **Ask, Refine, Trust** [[paper]](https://arxiv.org/abs/2311.07961)
  <em>Technique that uses critical questions to determine if an LLM generation needs refinement.</em> <sub>[Reasoning](BY_TOPIC.md#reasoning)</sub>

- **Branch-Solve-Merge** [[paper]](https://arxiv.org/abs/2310.15123)
  <em>Reasoning method to improve LLM Evaluation and Generation.</em> <sub>[Reward Models & Evaluation](BY_TOPIC.md#reward-models--evaluation)</sub>

- **MemWalker** [[paper]](https://arxiv.org/abs/2310.05029)
  <em>Novel memory architecture: builds & navigates a tree (structured long-term memory) via LLM prompting.</em> <sub>[Memory & Architectures](BY_TOPIC.md#memory--architectures)</sub>

- **Chain-of-Verification Reduces Hallucination** [[paper]](https://arxiv.org/abs/2309.11495)
  <em>Reduces hallucination by LLM self-identifying and verifying generated facts.</em> <sub>[Reasoning](BY_TOPIC.md#reasoning)</sub>

- **Instruction Backtranslation** [[paper]](https://arxiv.org/abs/2308.06259)
  <em>Self-Alignment method by predicting instructions for web documents.</em> <sub>[Synthetic Data](BY_TOPIC.md#synthetic-data) · [(Self-)Alignment](BY_TOPIC.md#self-alignment)</sub>

- **Leveraging Implicit Feedback** [[paper]](https://arxiv.org/abs/2307.14117)
  <em>Method to learn from human feedback in dialogue deployment data to improve LLM.</em> <sub>[(Self-)Alignment](BY_TOPIC.md#self-alignment)</sub>

- **Self-Notes** [[project]](https://github.com/facebookresearch/RAM/tree/main/projects/self_notes)
  <em>LLMs generate internal thoughts as they read text, enabling reasoning & memorization.</em> <sub>[Memory & Architectures](BY_TOPIC.md#memory--architectures)</sub>
