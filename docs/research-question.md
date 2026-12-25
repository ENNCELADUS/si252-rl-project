# Research question

> Can a cheap lead with cheap workers beat one strong model when nobody sees the score? When does the help of the workers pay? Does a rule learned by RL improve the teamwork?

**Win.** The team wins if its score is at least as good, it uses no more money and no more time, and it is strictly better on at least one of the three. The score is the official score of the submitted program, from 0 to 100. If one side is better in score and the other in money or time, nobody wins, and we report the trade-off.

**Why this question.** Real coding agents work with a lead that plans, gives tasks to workers, tests, and decides when to submit. Nobody sees the final score before the end. So more attempts alone do not help: the team must find its own mistakes. A worker can see a bug that the lead does not see. But its report costs money, and it can be wrong.

**A clear "the team loses here" is also a good result.** The goal is to find the boundary.

## Goals

1. A small math model of a lead that writes, asks for tests, and submits. Conditions for a win, with proofs.
2. A win/lose map, and the value of the workers, in simulation.
3. A comparison of the best plan, a rule learned by RL, and fixed routines.
4. A real test on hard olympiad problems: GPT-6.1 Sol alone, a team that DeepSeek leads, and the same team with RL advice.
5. A check of the model against the real runs.

The [method](method.md) gives the model. The [design](lead-team-design.md) gives the experiments. The [roadmap](roadmap.md) gives the state of the work.

## Not in scope

- Training or fine-tuning the language models. RL learns only the decision rule.
- Workers that talk to each other.
- A paid run of DeepSeek alone. The simulation makes this comparison.
- Our own problems or our own scorer.

## What would make the project fail

- The team wins only because it spends more money or time than the strong model.
- An agent sees the official score, the official tests or the subtask results during a run.
- The strong model has fewer tools or limits than the team.
- The report says that teamwork caused a win, but only the simulation compares the team with its lead alone.
- The RL rule is changed after the main test starts.

## The gap

The [literature review](literature-review.md) gives the papers. We found no paper that does any of these:

1. Compares a cheap lead with cheap **different** workers against a strong model at equal money **and** time, when nobody sees the score.
2. Gives a condition for a win that depends on which bugs the workers can find and the lead cannot.
3. Learns by RL when to write, test, ask for an explanation and submit, and then tests the rule as advice for a real lead.

Repeat the search before the report is final.
