# Research question

The **SWE theory** is the main part: many cheap models build one software project. The **SWE real test** lets the trained policies of this part direct real models on real software tasks. The **OI experiment** has its own theory and simulation, for one program: three small models against one strong GPT model.

## SWE theory

> A team of up to 20 small models and one strong model build the same software project, with the same money limit. For which limits and which value of time is the team better? Can one rule learned by RL direct the team better than workflows and heuristics that are tuned for each case?

The [theory](swe/theory.md) has the results T1 to T4. The [design](swe/design.md) has the world, the goals, the assumptions H13 to H17, and what would make this part fail. This part is a simulation, and calls no model. Score, dollars and hours are three separate results. 

**Answer.** The team is better with a small limit: with $8 and 1 point for an hour, ten small models with RL get 9 points more than one strong model. At 1 point for an hour, the two have the same score with $20. Above $20, or at 15 points for an hour, the strong model has a higher score than ten small models, but it costs more. One learned rule is better than the tuned workflows and heuristics for ten and twenty small models, in each of the 12 cases. H13 to H17 all hold. The [results](swe/results.md) have the numbers, and the cases where RL or the team does not win.

## SWE real test

> Does a policy that learned only in simulation direct three real small models better than a greedy rule? Is the team better than one strong model, or one small model alone, with the same money and time?

Each side changes the same open-source projects, and hidden tests decide. A task is solved only if all of them pass. The [design](swe/real.md) joins each part of the simulation to the real task, and says what would make this part fail.

## OI experiment

> Can three cheap models beat one strong model when nobody sees the score? When does the help of the workers pay, and when does communication pay? Does a team that a learned RL rule directs work better than one that a fixed routine directs?

**Win.** The team wins if its score is at least as good, it uses no more money and no more time, and it is strictly better on at least one of the three. The score is the official score of the submitted program, from 0 to 100. If one side is better in score and the other in money or time, nobody wins, and we report the trade-off.

**Why this question.** Real coding agents work in teams: somebody gives out the tasks, somebody tests, and somebody decides when to submit. Nobody sees the final score before the end. So more attempts alone do not help: the team must find its own mistakes, with its own tests. A worker can see a bug that the lead does not see. But its report costs money, and it can be wrong. And a worker that reads the ideas of the lead can copy its mistakes.

**A clear "the team loses here" is also a good result.** The goal is to find the boundary.

### Goals

1. A small math model of a team: who works, who reads, and when to submit. Conditions for a win, with proofs.
2. A win/lose map, and the value of the workers, in simulation.
3. A comparison of the best plan, a rule learned by RL, and fixed routines.

The [theory](oi/theory.md) gives the model. The [design](oi/design.md) gives the experiments. The [roadmap](roadmap.md) gives the state of the work.

### Not in scope

- Training or fine-tuning the language models. RL learns only the decision rule.
- Free group chat. Models read each other only when the director gives them a message.
- Our own problems or our own scorer.

### What would make this part fail

- The team wins only because it spends more money or time than the strong model.
- An agent sees the official score, the official tests or the subtask results during a run.
- One side has a tool, a test result or a budget that another side does not have. The runner tests no program for anybody.
- The report says that teamwork caused a win, but the team is not better than DeepSeek alone.
- The RL rule is changed after the main test starts.

### The gap

The [literature review](literature-review.md) gives the papers. We found no paper that does any of these:

1. Compares a cheap lead with cheap **different** workers against a strong model at equal money **and** time, when nobody sees the score.
2. Gives a condition for a win that depends on which bugs the workers can find and the lead cannot.
3. Learns by RL who works, who reads which message and when to submit, and then lets the rule direct real models without a visible score.

Repeat the search before the report is final.
