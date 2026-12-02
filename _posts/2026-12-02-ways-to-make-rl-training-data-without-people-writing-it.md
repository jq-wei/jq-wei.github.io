---
layout: post
title: "Ways to make RL training data without people writing it?"
date: 2026-12-02 15:00:00 +0100
description: "Post-training for LLM runs on tasks with verifiable solution, and often someone usually has to write those tasks."
tags: reinforcement-learning post-training self-play synthetic-environments llm
categories: reinforcement-learning
giscus_comments: true
related_posts: true
---
Post-training for LLM runs on tasks with verifiable solution, and often someone usually has to write those tasks. I came to two ‘recent’ papers try to evaluate where human can contribute most in the steps.  

## Absolute Zero: a model that sets its own exercises

[Absolute Zero](https://arxiv.org/abs/2505.03335) (Zhao et al., 2025) proposed a framework to let the model train itself, similar to RSI style, where one model plays two roles:

- proposer: writes a small Python program and an input
- solver: answers questions about programs from a growing pool

The tasks created in this setup is only coding ones. And the author found out that math capability is increased even though not trained on. But on the other hand, self-play works when every task and solution can be checked programmably, most real work does not.

In this paper,  three kinds of task creation paradigms: 

1. deduction, predict the output from a program and an input, 
2. abduction, find an input that gives a known output, and 
3. induction, write a program that matches a few input and output pairs. 

A Python executor checks that each proposed program runs and gives the same result twice, and it checks every answer.

Because of the role division of the model, there are two types of rewards. The solver tries each new task several times, the solver reward is just $\bar r_{\text{solve}}$ . The proposer earns one minus the solve rate, but nothing if the solver always or never succeeds. So the proposer is paid for tasks at the edge of what the model can learn (mixing success and fails):

$$
r_{\text{propose}} =
\begin{cases}
0 & \text{if } \bar r_{\text{solve}} = 0  \\
1 - \bar r_{\text{solve}} & \text{otherwise}
\end{cases}
$$

Both kinds of response, from proposer and solver, go into one batch, each reward is normalized within its own task type and role, and the same weights are updated once. The paper calls this Task-Relative REINFORCE++, with six baselines in place of one:

$$
A_{\text{task},\,\text{role}} = \frac{r - \mu_{\text{task},\,\text{role}}}{\sigma_{\text{task},\,\text{role}}},
\qquad \text{task} \in \{\text{deduction}, \text{abduction}, \text{induction}\},\;
\text{role} \in \{\text{propose}, \text{solve}\}
$$

On Qwen2.5-7B-Coder, the result averages 61.6 on coding benchmarks and 39.1 on math, against 61.3 and 33.5 for a model trained on 12,000 curated coding problems. It trained only on code, yet its math scores rose by 10.9 to 15.2 points. The margins are small, though. 

## Agent World Model: a thousand synthetic apps

[Agent World Model](https://arxiv.org/abs/2602.10090) (Wang et al., 2026, from Snowflake and UNC Chapel Hill) goes after multi-turn tool use. GPT-5 writes 1,000 application scenarios from 100 domain names, ten tasks for each, a SQLite database behind each app (about 18 tables on average), and Python code that exposes the app as MCP tools, about 35 per app. Code that fails is rewritten with its error message, up to five times.

<img src="/assets/img/ways-to-make-rl-training-data/Screenshot_2026-12-02_at_15.42.43.png" width="80%" alt="Screenshot 2026-12-02 at 15.42.43.png">

A rollout that breaks the output format stops with a reward of -1. Otherwise GPT-5 acts as the judge, reading the trajectory together with the difference between the database before and after:

$$
R =
\begin{cases}
-1 & \text{output format broken (the rollout stops)} \\
1 & \text{task completed} \\
0.1 & \text{task partly completed} \\
0 & \text{otherwise}
\end{cases}
$$

This mix beat both a check in code alone and a judge alone. The authors train Qwen3 at 4B, 8B and 14B with GRPO on 526 of the environments, for up to 20 turns, keeping only the last three turns in the model’s context. One useful setup here is that training has to see the same truncated history as inference. They split each trajectory into one training sample per turn, each with the three-turn window the model actually saw. With the same window in training and inference, the 4B model scores 22.6 on τ²-bench; with opposite settings in training and inference, it falls to 9.4.

Even though the paper is formulated as RL, it stays close enough to distillation since the apps, tasks and data come from GPT-5, and used as judge. 

Neither paper removes the need for something that can check the work: Absolute Zero relies on a Python executor, and Agent World Model on a database and a stronger model as judge. Where neither exists, as with a clinical letter or a legal opinion, someone still has to write the task and say what a good answer looks like.

Ref

- Zhao et al., [Absolute Zero: Reinforced Self-play Reasoning with Zero Data](https://arxiv.org/abs/2505.03335), 2025. Code: [LeapLabTHU/Absolute-Zero-Reasoner](https://github.com/LeapLabTHU/Absolute-Zero-Reasoner)
- Wang et al., [Agent World Model: Infinity Synthetic Environments for Agentic Reinforcement Learning](https://arxiv.org/abs/2602.10090), 2026. Code: [Snowflake-Labs/agent-world-model](https://github.com/Snowflake-Labs/agent-world-model)