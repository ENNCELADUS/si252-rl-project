# Research question

The project has two parts. **Part II** is the main theory: many cheap models build one software project. **Part I** is the experiment: three small models against one strong GPT model on olympiad problems. It has its own theory, for one program.

## Part II: theory of a software project

> Can a team of up to 20 cheap models build a software project better than one strong model, with little money and a deadline? When does the team win on score, money and time, and which workflow collapses when the team grows?

The [theory](swe-theory.md) has the results T1 to T4. The [design](spec/swe-design.md) has the world, the goals, the assumptions H13 to H16, and what would make this part fail. This part is a simulation, and calls no model.

## Part I: experiment on olympiad problems

> Can three cheap models beat one strong model when nobody sees the score? When does the help of the workers pay, and when does communication pay? Does a team that a learned RL rule directs work better than one that a fixed routine directs?

**Win.** The team wins if its score is at least as good, it uses no more money and no more time, and it is strictly better on at least one of the three. The score is the official score of the submitted program, from 0 to 100. If one side is better in score and the other in money or time, nobody wins, and we report the trade-off.

**Why this question.** Real coding agents work in teams: somebody gives out the tasks, somebody tests, and somebody decides when to submit. Nobody sees the final score before the end. So more attempts alone do not help: the team must find its own mistakes, with its own tests. A worker can see a bug that the lead does not see. But its report costs money, and it can be wrong. And a worker that reads the ideas of the lead can copy its mistakes.

**A clear "the team loses here" is also a good result.** The goal is to find the boundary.

**What this test can show about Part II.** An olympiad problem is one program, and not a project with many modules. So the real runs do not test T1 to T4. They give real values for prices, minutes, false alarms and missing verdicts, which the [ranges of Part II](spec/swe-design.md#values) use.

### Goals

1. A small math model of a team: who works, who reads, and when to submit. Conditions for a win, with proofs.
2. A win/lose map, and the value of the workers, in simulation.
3. A comparison of the best plan, a rule learned by RL, and fixed routines.
4. A real test on hard olympiad problems: GPT-6.1 Sol alone, DeepSeek alone, and the team that the RL rule directs.
5. A check of the model against the real runs.

The [method](method.md) gives the model. The [design](spec/oi-design.md) gives the experiments. The [roadmap](roadmap.md) gives the state of the work.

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
