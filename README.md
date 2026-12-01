# Hospital Policy Assistant — RLHF, Reward Design & GRPO

Follow-on to [llama3-finetune-qa](https://github.com/HW0006/llama3-finetune-qa). Same base model (Qwen2.5-0.5B-Instruct) and the same 6 public hospital-policy topics, taken further with reinforcement learning.

## Notebooks

- [`dpo_healthcare_qa.ipynb`](dpo_healthcare_qa.ipynb): reward rubric, preference-data curation, and DPO with TRL.
- [`grpo_policy_agent.ipynb`](grpo_policy_agent.ipynb): GRPO written out in PyTorch on a multi-turn agent. The model has to `SEARCH` a policy library and then `ANSWER`. It covers:
  - outcome + process + safety rewards
  - red-teaming the reward for hacks before training
  - token masking for credit assignment
  - an eval harness run before and after training
  - an optional naive-reward ablation
- [`trio_concurrent_rollouts.ipynb`](trio_concurrent_rollouts.ipynb): the systems side. It runs the GRPO agent's rollouts concurrently with [Trio](https://trio.readthedocs.io) against a simulated inference server. It covers:
  - nurseries (structured concurrency) for a whole GRPO batch
  - `CapacityLimiter` for server rate limits
  - timeouts, retries and per-episode time budgets with cancel scopes
  - error propagation without orphaned tasks
  - an actor/learner pipeline over memory channels, and the policy staleness it creates
- [`numpy_rl_from_scratch.ipynb`](numpy_rl_from_scratch.ipynb): the same policy-gradient ideas in plain NumPy, small enough to see every number. A 5×5 gridworld with no PyTorch, Gym or autograd. It covers:
  - a vectorized environment (256 robots stepped with array ops)
  - REINFORCE with a hand-derived, finite-difference-checked gradient
  - no baseline vs. a value baseline vs. the GRPO group baseline, with gradient noise measured
  - a local optimum (the policy learns to hide) and an entropy-bonus fix
  - value iteration and `np.linalg.solve` to grade learned policies against the optimum

The DPO and GRPO notebooks run on a free Colab T4 GPU. The Trio and NumPy notebooks need no GPU. The Trio speed-ups are measured against simulated latency, not real model throughput. The NumPy notebook runs in about 12 seconds on a laptop CPU.

## Explainers

- [Kid-friendly explainer](https://hw0006.github.io/llama3-rlhf-healthcare/grpo_explainer.html) (`grpo_explainer.html`): a hand-drawn, kid-friendly walkthrough of the GRPO notebook.
- [Trio kid-friendly explainer](https://hw0006.github.io/llama3-rlhf-healthcare/trio_explainer.html) (`trio_explainer.html`): a hand-drawn walkthrough of the Trio notebook.
- [NumPy RL kid-friendly explainer](https://hw0006.github.io/llama3-rlhf-healthcare/numpy_rl_explainer.html) (`numpy_rl_explainer.html`): a hand-drawn walkthrough of the NumPy notebook.
- [Technical explainer](https://hw0006.github.io/llama3-rlhf-healthcare/grpo_explainer_technical.html) (`grpo_explainer_technical.html`): a technical walkthrough with diagrams.

## Caveat

Fine-tuning and RL shape behavior, not facts. The policy text here is public guidance, not any hospital's actual policy.
