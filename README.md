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

Both run on a free Colab T4 GPU.

## Explainers

- [Kid-friendly explainer](https://hw0006.github.io/llama3-rlhf-healthcare/grpo_explainer.html) (`grpo_explainer.html`): a hand-drawn, kid-friendly walkthrough of the GRPO notebook.
- [Technical explainer](https://hw0006.github.io/llama3-rlhf-healthcare/grpo_explainer_technical.html) (`grpo_explainer_technical.html`): a technical walkthrough with diagrams.

## Caveat

Fine-tuning and RL shape behavior, not facts. The policy text here is public guidance, not any hospital's actual policy.
