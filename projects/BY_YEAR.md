<!-- AUTO-GENERATED from projects.yaml by generate_readme.py. Do not edit by hand: edit projects.yaml and re-run the script. -->
# RAM Projects

**View by:** [📂 Topic](README.md) &nbsp;|&nbsp; 📅 **Year**

Here we list projects undertaken in the RAM framework that are shared publicly, either in the form of papers, public tasks and/or shared model code. This directory also contains subfolders for some of the projects which are housed in the RAM repo, others are maintained via external websites.

**Jump to:** [2026](#2026) (21) · [2025](#2025) (30) · [2024](#2024) (20) · [2023](#2023) (9)

## 2026

- **AutoClimb** [[blog]](https://facebookresearch.github.io/RAM/blogs/autoclimb/)
  _Long-horizon agents improve their own rubric-based RL rewards from experience, boosting performance on coding, computer-use and auto post-training tasks._ <sub>[Autoresearch & Co-Improvement](README.md#autoresearch--co-improvement) · [Agents](README.md#agents) · [Reward Models & Evaluation](README.md#reward-models--evaluation)</sub>

- **TastyBench** [[blog]](https://facebookresearch.github.io/RAM/blogs/tastybench/) [[dataset]](https://huggingface.co/datasets/facebook/TastyBench)
  _Evaluates how well AI models select and generate research ideas by implementing them with a fixed pipeline and measuring the results._ <sub>[Autoresearch & Co-Improvement](README.md#autoresearch--co-improvement) · [Reward Models & Evaluation](README.md#reward-models--evaluation)</sub>

- **Self-Improving Memory** [[blog]](https://facebookresearch.github.io/RAM/blogs/self_improving_memory/) [[tweet]](https://x.com/jaseweston/status/2122691693543817397)
  _The model discovers its own memory skills via meta-optimization, then distills them into its weights._ <sub>[Memory & Architectures](README.md#memory--architectures) · [Agents](README.md#agents)</sub>

- **Self-Improving Post-Thinking** [[paper]](https://arxiv.org/abs/2601.21343) [[blog]](https://facebookresearch.github.io/RAM/blogs/post_thinking/) [[tweet]](https://x.com/jaseweston/status/2119885922699546932)
  _Teaches models to judge the safety, correctness and confidence of their own generations after answering._ <sub>[Pre- and Mid-Training](README.md#pre--and-mid-training)</sub>

- **Aligning Autoresearch** [[paper]](https://arxiv.org/abs/2610.38882) [[tweet]](https://x.com/jaseweston/status/2115992445930311714)
  _Humans & AI are better together: studies the human role in autoresearch, and how to evaluate & train aligned co-research agents._ <sub>[Autoresearch & Co-Improvement](README.md#autoresearch--co-improvement) · [Agents](README.md#agents)</sub>

- **HackBench** [[paper]](https://arxiv.org/abs/2610.38882) [[blog]](https://facebookresearch.github.io/RAM/blogs/hackbench/) [[dataset]](https://huggingface.co/datasets/facebook/hackbench) [[tweet]](https://x.com/jaseweston/status/2114709989826953719)
  _Benchmark for detecting & localizing reward hacking in autoresearch agents; frontier models fail._ <sub>[Reward Models & Evaluation](README.md#reward-models--evaluation) · [Autoresearch & Co-Improvement](README.md#autoresearch--co-improvement)</sub>

- **Self-Direction** [[paper]](https://arxiv.org/abs/2610.31846) [[project]](https://self-direction.github.io/)
  _Agents turn each mistake into a small LoRA skill, so lessons from failures persist and get reused._ <sub>[Memory & Architectures](README.md#memory--architectures) · [Agents](README.md#agents)</sub>

- **AutoInteract** [[paper]](https://arxiv.org/abs/2610.38882) [[blog]](https://facebookresearch.github.io/RAM/blogs/autointeract/) [[tweet]](https://x.com/jaseweston/status/2108176858520924594)
  _Trains AIs to be better collaborators via RL with simulated humans in challenging multi-turn interactions._ <sub>[Autoresearch & Co-Improvement](README.md#autoresearch--co-improvement) · [Agents](README.md#agents) · [(Self-)Alignment](README.md#self-alignment)</sub>

- **Agent Plasticity** [[paper]](https://arxiv.org/abs/2610.08902)
  _Measures how efficiently agents turn experience into held-out gains; frontier models show sharply different trajectories._ <sub>[Agents](README.md#agents) · [Autoresearch & Co-Improvement](README.md#autoresearch--co-improvement) · [Reward Models & Evaluation](README.md#reward-models--evaluation)</sub>

- **GitSwarm** [[paper]](https://arxiv.org/abs/2610.04862)
  _Agents build on each other's work in a shared Git repo so inference compounds; solves all 30 IMOProofBench-Advanced problems._ <sub>[Agents](README.md#agents) · [Autoresearch & Co-Improvement](README.md#autoresearch--co-improvement) · [Reasoning](README.md#reasoning)</sub>

- **AutoBenchmark** [[paper]](https://arxiv.org/abs/2610.38882) [[blog]](https://facebookresearch.github.io/RAM/blogs/autobench/) [[tweet]](https://x.com/jaseweston/status/2105305463784935791)
  _Agents create benchmarks automatically; human-agent collaboration gives big wins, especially in ideation._ <sub>[Autoresearch & Co-Improvement](README.md#autoresearch--co-improvement) · [Reward Models & Evaluation](README.md#reward-models--evaluation)</sub>

- **Thinking Before Thinking** [[paper]](https://arxiv.org/abs/2609.38147)
  _Agentic meta-reasoning: a controller decides what work to build on, explore or stop, beating direct control on long runs._ <sub>[Agents](README.md#agents) · [Reasoning](README.md#reasoning)</sub>

- **Unslopping AI** [[paper]](https://arxiv.org/abs/2610.38882) [[blog]](https://facebookresearch.github.io/RAM/blogs/unslop/) [[tweet]](https://x.com/jaseweston/status/2104564368792854860)
  _Removes AI slop via RL with rubrics learned from the gap between expert human and model writing (RL-XAR)._ <sub>[(Self-)Alignment](README.md#self-alignment) · [Reward Models & Evaluation](README.md#reward-models--evaluation) · [Autoresearch & Co-Improvement](README.md#autoresearch--co-improvement)</sub>

- **AI Research Preference Models** [[paper]](https://arxiv.org/abs/2608.13940)
  _Predicts which candidate solutions are most promising before running them, so AI research agents spend compute better._ <sub>[Autoresearch & Co-Improvement](README.md#autoresearch--co-improvement) · [Reward Models & Evaluation](README.md#reward-models--evaluation)</sub>

- **Autodata** [[paper]](https://arxiv.org/abs/2606.25996) [[blog]](https://facebookresearch.github.io/RAM/blogs/autodata/) [[tweet]](https://x.com/jaseweston/status/2070117091521204521)
  _An agentic data scientist that creates high quality data, converting inference compute into better training._ <sub>[Synthetic Data](README.md#synthetic-data) · [Autoresearch & Co-Improvement](README.md#autoresearch--co-improvement)</sub>

- **Principia** [[paper]](https://arxiv.org/abs/2603.18886) [[blog]](https://facebookresearch.github.io/RAM/blogs/principia) [[tweet]](https://x.com/jaseweston/status/2040062089725645039)
  _Reasoning over Mathematical Objects._ <sub>[Reasoning](README.md#reasoning)</sub>

- **ParaGator** [[paper]](https://arxiv.org/abs/2603.18886) [[blog]](https://facebookresearch.github.io/RAM/blogs/paragator/) [[tweet]](https://x.com/jaseweston/status/2038609971160424748)
  _Train generation with pass@k, and aggregation with pass@1 on-policy, end-to-end for better results._ <sub>[Reasoning](README.md#reasoning)</sub>

- **RLLM** [[paper]](https://arxiv.org/abs/2603.18886) [[blog]](https://facebookresearch.github.io/RAM/blogs/rllm/) [[tweet]](https://x.com/jaseweston/status/2036119252214620513)
  _Unified Post-Training via On-Policy-Trained LM-as-RM._ <sub>[Reward Models & Evaluation](README.md#reward-models--evaluation)</sub>

- **CharacterFlywheel** [[paper]](https://arxiv.org/abs/2603.01973)
  _Continual learning in production (with humans-in-the-loop)._ <sub>[(Self-)Alignment](README.md#self-alignment)</sub>

- **Thinking Mid-training: RL of Interleaved Reasoning** [[paper]](https://arxiv.org/abs/2601.21343) [[blog]](https://facebookresearch.github.io/RAM/blogs/thinking_midtraining/) [[tweet]](https://x.com/jaseweston/status/2041864833214095484)
  _An intermediate SFT+RL mid-training phase to teach models how to think._ <sub>[Pre- and Mid-Training](README.md#pre--and-mid-training)</sub>

- **Self-Improving Pretraining** [[paper]](https://arxiv.org/abs/2601.21343)
  _Uses a strong post-trained model to rewrite pretraining data & judge rollouts, building in safety, factuality & quality early._ <sub>[Pre- and Mid-Training](README.md#pre--and-mid-training)</sub>

## 2025

- **AI & Human Co-Improvement** [[paper]](https://arxiv.org/abs/2512.05356) [[tweet]](https://x.com/jaseweston/status/1996773506114101473)
  _Position paper: rather than self-improving AI alone, target human-AI co-improvement as the path to safer co-superintelligence._ <sub>[Autoresearch & Co-Improvement](README.md#autoresearch--co-improvement) · [Surveys & Position Papers](README.md#surveys--position-papers)</sub>

- **Experience Synthesis** [[paper]](https://arxiv.org/abs/2511.03773) [[tweets]](https://x.com/jaseweston/status/1986613046047846569)
  _Scaling training environments for RL by simulating them with reasoning LLMs._ <sub>[Agents](README.md#agents)</sub>

- **RAM 2 Workshop at COLM 2025** [[website]](https://facebookresearch.github.io/RAM/workshop/COLM_2025/)
  _Reasoning, Attention & Memory – 10 Years On: a retrospective on the decade since the first RAM workshop (NeurIPS 2015), and new directions for the next._ <sub>[Reasoning](README.md#reasoning) · [Memory & Architectures](README.md#memory--architectures)</sub>

- **RESTRAIN** [[paper]](https://arxiv.org/abs/2510.02172) [[tweets]](https://x.com/jaseweston/status/1974000962219225271)
  _Self-training RL method that improves over other label-free / test-time training methods._ <sub>[Reasoning](README.md#reasoning)</sub>

- **HERO** [[paper]](https://arxiv.org/abs/2510.07242) [[tweets]](https://x.com/jaseweston/status/1977756142571864539)
  _Combines sparse verifiable and dense RMs into a hybrid reward to give better results._ <sub>[Reward Models & Evaluation](README.md#reward-models--evaluation)</sub>

- **Early Experience** [[paper]](https://arxiv.org/abs/2510.08558) [[tweets]](https://x.com/jaseweston/status/1979179944258265358)
  _SFT is sparse; RL on long-horizons is hard. EE provides new mid-training signals that help._ <sub>[Agents](README.md#agents)</sub>

- **SPICE** [[paper]](https://arxiv.org/abs/2510.24684) [[tweets]](https://x.com/jaseweston/status/1983343787465150814)
  _Challenger creates tasks grounded on documents, Reasoner solves them in self-play, both trained by RL._ <sub>[Synthetic Data](README.md#synthetic-data) · [(Self-)Alignment](README.md#self-alignment)</sub>

- **WaltzRL** [[paper]](https://arxiv.org/abs/2510.08240) [[tweets]](https://x.com/jaseweston/status/1978185306999341256)
  _Method to improve safety alignment through multi-agent RL._ <sub>[(Self-)Alignment](README.md#self-alignment)</sub>

- **AggLM** [[paper]](https://arxiv.org/abs/2509.06870) [[tweets]](https://x.com/jaseweston/status/1965233976949543194)
  _Uses RL to train an LLM solution aggregator, with strong results._ <sub>[Reasoning](README.md#reasoning)</sub>

- **DARLING** [[paper]](https://arxiv.org/abs/2509.02534)
  _Method to optimize quality+diversity reward to give gains on each over conventional GRPO RL._ <sub>[Reward Models & Evaluation](README.md#reward-models--evaluation) · [(Self-)Alignment](README.md#self-alignment)</sub>

- **RLHI** [[paper]](https://x.com/jaseweston/status/1972851921255051489) [[tweets]](https://x.com/jaseweston/status/1972851921255051489)
  _Method to RL train from organic Human Interaction (aka RLHI) which helps._ <sub>[(Self-)Alignment](README.md#self-alignment)</sub>

- **Stochastic activations** [[paper]](https://arxiv.org/abs/2509.22358) [[tweets]](https://x.com/jaseweston/status/1972649914233389062)
  _Select between several non-linear functions in the feed-forward layers of an LLM._ <sub>[Memory & Architectures](README.md#memory--architectures)</sub>

- **StepWiser** [[paper]](https://arxiv.org/abs/2508.19229)
  _Stepwise Generative Judge trained with RL. SOTA on ProcessBench; gains when used at train/test time._ <sub>[Reasoning](README.md#reasoning) · [Reward Models & Evaluation](README.md#reward-models--evaluation)</sub>

- **OptimalThinkingBench** [[project]](otb) [[paper]](https://arxiv.org/abs/2508.13141)
  _New benchmark measuring overthinking & underthinking of LLMs._ <sub>[Reasoning](README.md#reasoning)</sub>

- **Reasoning for Factuality** [[paper]](https://www.arxiv.org/abs/2508.05618)
  _Shows how to learn CoTs that improve factuality via a new reward function._ <sub>[Reasoning](README.md#reasoning) · [Reward Models & Evaluation](README.md#reward-models--evaluation)</sub>

- **ASTRO** [[paper]](https://arxiv.org/abs/2507.00417)
  _Teaching LLMs to reason by reflecting and backtracking in-context._ <sub>[Reasoning](README.md#reasoning)</sub>

- **NaturalThoughts** [[paper]](https://arxiv.org/abs/2507.01921)
  _Creates better CoT distillation emphasizing difficult and diverse reasoning._ <sub>[Reasoning](README.md#reasoning)</sub>

- **CoT-Self-Instruct** [[paper]](https://arxiv.org/abs/2507.23751)
  _Create synthetic data using reasoning followed by filtering for high quality, for large gains._ <sub>[Synthetic Data](README.md#synthetic-data)</sub>

- **Bridging Online and Offline RL** [[paper]](https://arxiv.org/abs/2506.21495)
  _Mix verifiable & non-verifiable tasks, comparing semi-online DPO & GRPO (similar results)._ <sub>[Reasoning](README.md#reasoning) · [(Self-)Alignment](README.md#self-alignment)</sub>

- **Self-Challenging LLM Agents** [[paper]](https://arxiv.org/abs/2506.01716)
  _LLM creates own challenging agentic tool-use tasks, resulting in better agentic performance._ <sub>[Agents](README.md#agents) · [Synthetic Data](README.md#synthetic-data) · [(Self-)Alignment](README.md#self-alignment)</sub>

- **Recycling the Web** [[paper]](https://arxiv.org/abs/2506.04689)
  _A method to create more high quality pretraining data via rewriting low quality documents._ <sub>[Pre- and Mid-Training](README.md#pre--and-mid-training) · [Synthetic Data](README.md#synthetic-data)</sub>

- **J1** [[paper]](https://arxiv.org/abs/2505.10320)
  _Learns CoTs for LLM-as-a-Judge via GRPO, outperforms EvalPlanner & Distilled R1 models at 8B and 70B scale._ <sub>[Reward Models & Evaluation](README.md#reward-models--evaluation)</sub>

- **Multi-token attention** [[project]](mta) [[paper]](https://arxiv.org/abs/2504.00927)
  _Attention mechanism that can focus on multiple tokens simultaneously._ <sub>[Memory & Architectures](README.md#memory--architectures)</sub>

- **SWEET-RL** [[project]](https://github.com/facebookresearch/sweet_rl)
  _Training Multi-Turn LLM Agents on Collaborative Reasoning Tasks._ <sub>[Reasoning](README.md#reasoning) · [Agents](README.md#agents)</sub>

- **NaturalReasoning: Reasoning in the Wild with 2.8M Challenging Questions** [[paper]](https://arxiv.org/abs/2502.13124)
  _Scaling reasoning capabilities with diverse and high-quality questions._ <sub>[Synthetic Data](README.md#synthetic-data)</sub>

- **Solve & Verify** [[paper]](https://arxiv.org/abs/2502.14948)
  _A self-play framework for LLMs to learn how to code by writing code & unit tests._ <sub>[(Self-)Alignment](README.md#self-alignment)</sub>

- **An Overview of LLMs for Statisticians** [[paper]](https://arxiv.org/abs/2502.17814)
  _Survey (in The American Statistician) of where statistics can make LLMs more trustworthy, e.g. uncertainty quantification._ <sub>[Surveys & Position Papers](README.md#surveys--position-papers)</sub>

- **Eval-Planner** [[paper]](https://arxiv.org/abs/2501.18099)
  _Learning powerful plan+execution CoTs for LLM-as-a-Judge critics, SOTA on RewardBench._ <sub>[Reward Models & Evaluation](README.md#reward-models--evaluation)</sub>

- **RIP** [[paper]](https://arxiv.org/abs/2501.18578)
  _A method to *curate* high quality data, or *create* high quality synthetic data. Gives large improvements._ <sub>[Synthetic Data](README.md#synthetic-data) · [(Self-)Alignment](README.md#self-alignment)</sub>

- **Diversity Preference Optimization** [[paper]](https://arxiv.org/abs/2501.18101)
  _SOTA LLMs have model collapse. DivPO training improves diversity with similar quality._ <sub>[(Self-)Alignment](README.md#self-alignment)</sub>

## 2024

- **Coconut (Continuous Chain-of-Thought)** [[project]](https://github.com/facebookresearch/coconut)
  _Training LLMs to reason in continuous latent space (rather than using language)._ <sub>[Reasoning](README.md#reasoning)</sub>

- **Byte Latent Transformer** [[paper]](https://arxiv.org/abs/2412.09871)
  _New Byte-level LLM architecture that matches tokenization-based LLM performance at scale._ <sub>[Memory & Architectures](README.md#memory--architectures)</sub>

- **Self-Consistency Preference Optimization** [[paper]](https://arxiv.org/abs/2411.04109)
  _Self-training without human labels that matches supervised training performance._ <sub>[(Self-)Alignment](README.md#self-alignment)</sub>

- **Adaptive Decoding via Latent Preference Optimization** [[paper]](https://arxiv.org/abs/2411.09661)
  _New layer that selects decoding params automatically *per token*._ <sub>[Memory & Architectures](README.md#memory--architectures)</sub>

- **Thinking LLMs** [[paper]](https://arxiv.org/abs/2410.10630)
  _Train LLMs to write down their internal thoughts before responding to general instructions (non-verifiable tasks)._ <sub>[Reasoning](README.md#reasoning) · [(Self-)Alignment](README.md#self-alignment)</sub>

- **Backtracking Improves Generation Safety** [[paper]](https://arxiv.org/abs/2409.14586)
  _Trains LLMs to generate a RESET token if the partial-generation is bad._ <sub>[Reasoning](README.md#reasoning)</sub>

- **Source2Synth** [[paper]](https://arxiv.org/abs/2409.08239)
  _Generating synthetic data from real sources to improve LLMs on complex reasoning tasks._ <sub>[Synthetic Data](README.md#synthetic-data)</sub>

- **Self-Taught Evaluators** [[project]](./self_taught_evaluator)
  _Improving LLM-as-a-Judge using iteratively generated synthetic data only (no human annotation)._ <sub>[Reward Models & Evaluation](README.md#reward-models--evaluation)</sub>

- **Instruction Back-and-Forth Translation** [[paper]](https://arxiv.org/abs/2408.04614)
  _Improves Instruction Backtranslation by rewriting the web document._ <sub>[Synthetic Data](README.md#synthetic-data) · [(Self-)Alignment](README.md#self-alignment)</sub>

- **System 2 Distillation** [[paper]](https://arxiv.org/abs/2407.06023)
  _Distilling reasoning traces (System 2) back into the Transformer (System 1)._ <sub>[Reasoning](README.md#reasoning)</sub>

- **Meta-Rewarding LLMs** [[paper]](https://arxiv.org/abs/2407.19594)
  _LLMs that can judge their own judgments to self-improve both acting & evaluating actions._ <sub>[(Self-)Alignment](README.md#self-alignment)</sub>

- **From decoding to meta-generation** [[paper]](https://arxiv.org/abs/2406.16838)
  _Survey paper on reasoning methods._ <sub>[Reasoning](README.md#reasoning) · [Surveys & Position Papers](README.md#surveys--position-papers)</sub>

- **Length Following** [[project]](length_instruct)
  _Method to make LLMs follow length instructions much better & remove length bias in evaluations._ <sub>[(Self-)Alignment](README.md#self-alignment)</sub>

- **Contextual Position Encoding** [[project]](cope)
  _New attention mechanism that fixes problems in copying & counting for Transformers._ <sub>[Memory & Architectures](README.md#memory--architectures)</sub>

- **Iterative Reasoning Preference Optimization** [[paper]](https://arxiv.org/abs/2404.19733)
  _Shows how to use iterative DPO to train CoTs on verifiable reasoning tasks._ <sub>[Reasoning](README.md#reasoning) · [(Self-)Alignment](README.md#self-alignment)</sub>

- **Reverse Training** [[paper]](https://arxiv.org/abs/2403.13799)
  _Method for pretraining that helps the reversal curse & improves performance._ <sub>[Memory & Architectures](README.md#memory--architectures)</sub>

- **Branch-Train-MiX** [[paper]](https://arxiv.org/abs/2403.07816)
  _Novel MoE architecture that is very efficient during training._ <sub>[Memory & Architectures](README.md#memory--architectures)</sub>

- **Beyond A\*** [[paper]](https://arxiv.org/abs/2402.14083)
  _Better Planning with Transformers via Search Dynamics Bootstrapping._ <sub>[Reasoning](README.md#reasoning)</sub>

- **ToolVerifier** [[paper]](https://arxiv.org/abs/2402.14158)
  _Generalization to New Tools via Self-Verification._ <sub>[Reasoning](README.md#reasoning) · [Agents](README.md#agents) · [Synthetic Data](README.md#synthetic-data)</sub>

- **Self-Rewarding LLMs** [[paper]](https://arxiv.org/abs/2401.10020)
  _Shows LLMs can judge themselves to self-improve without human feedback._ <sub>[Reward Models & Evaluation](README.md#reward-models--evaluation) · [(Self-)Alignment](README.md#self-alignment)</sub>

## 2023

- **Iterative DPO & Cringe Loss** [[paper]](https://arxiv.org/abs/2312.16682)
  _Shows iterative learning improves alignment._ <sub>[(Self-)Alignment](README.md#self-alignment)</sub>

- **System 2 Attention** [[paper]](https://arxiv.org/abs/2311.11829)
  _Make LLM plan what it attends to as a generative process, decreasing bias & increasing factuality._ <sub>[Reasoning](README.md#reasoning)</sub>

- **Ask, Refine, Trust** [[paper]](https://arxiv.org/abs/2311.07961)
  _Technique that uses critical questions to determine if an LLM generation needs refinement._ <sub>[Reasoning](README.md#reasoning)</sub>

- **Branch-Solve-Merge** [[paper]](https://arxiv.org/abs/2310.15123)
  _Reasoning method to improve LLM Evaluation and Generation._ <sub>[Reward Models & Evaluation](README.md#reward-models--evaluation)</sub>

- **MemWalker** [[paper]](https://arxiv.org/abs/2310.05029)
  _Novel memory architecture: builds & navigates a tree (structured long-term memory) via LLM prompting._ <sub>[Memory & Architectures](README.md#memory--architectures)</sub>

- **Chain-of-Verification Reduces Hallucination** [[paper]](https://arxiv.org/abs/2309.11495)
  _Reduces hallucination by LLM self-identifying and verifying generated facts._ <sub>[Reasoning](README.md#reasoning)</sub>

- **Instruction Backtranslation** [[paper]](https://arxiv.org/abs/2308.06259)
  _Self-Alignment method by predicting instructions for web documents._ <sub>[Synthetic Data](README.md#synthetic-data) · [(Self-)Alignment](README.md#self-alignment)</sub>

- **Leveraging Implicit Feedback** [[paper]](https://arxiv.org/abs/2307.14117)
  _Method to learn from human feedback in dialogue deployment data to improve LLM._ <sub>[(Self-)Alignment](README.md#self-alignment)</sub>

- **Self-Notes** [[project]](self_notes)
  _LLMs generate internal thoughts as they read text, enabling reasoning & memorization._ <sub>[Memory & Architectures](README.md#memory--architectures)</sub>
