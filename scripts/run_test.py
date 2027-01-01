"""The real test on software tasks. Every command except `score` makes paid API calls.

uv run --locked --env-file .env python scripts/run_test.py plan --role pilot
uv run --locked --env-file .env python scripts/run_test.py calibrate --task TASK
uv run --locked --env-file .env python scripts/run_test.py play --role pilot
uv run --locked python scripts/run_test.py score
"""

import argparse
import csv
import json
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from statistics import mean, median

import torch

from cheap_teams import deepswe, swe_real
from cheap_teams.swe_directors import DIRECTORS
from cheap_teams.swe_ppo import Learned, load
from cheap_teams.team import FABLE, FLASH, HY4, MIMO, Run, price

ROOT = Path(__file__).resolve().parents[1]
DATABASE = ROOT / "results/results.sqlite"
SIDES = {"rl": None, "greedy": None, "fable": FABLE, "flash": FLASH}
MODELS = {"flash": FLASH, "mimo": MIMO, "hy4": HY4, "fable": FABLE}
PLANNER = "flash"  # its plan is used by both teams
# In the simulation: the money limit that the real one must match, the price of the best
# small model, and the share of its price and the tokens of the first draft of a worker.
LIMIT, PRICE, FIRST, TOKENS = 8.0, 0.12, 0.9, 18_000
POLICY = "results/swe_policy_seed_{}.pt"
GREEDY = {"tries": 0.0, "bonus": 0.75, "hold": 0.0, "gate": 1e4, "path": 0.0}
GREEDY |= {"scarce": 0.1, "stop": 0.3, "parallel": 2.0, "patience": 0.0, "jobs": 1.0}
GREEDY |= {"retry": 0.8, "hours": 0.5, "spend": 1.0, "finish": 0.0}
TABLES = """
CREATE TABLE IF NOT EXISTS run(
  id INTEGER PRIMARY KEY, phase TEXT, task TEXT, side TEXT, repeat INTEGER,
  started TEXT, most REAL, end TEXT, error TEXT, money REAL, wasted REAL,
  minutes REAL, solved REAL, f2p REAL, p2p REAL);
CREATE TABLE IF NOT EXISTS call(
  run INTEGER REFERENCES run(id), agent TEXT, model TEXT, input INTEGER,
  cached INTEGER, cache_write INTEGER, output INTEGER, reasoning INTEGER,
  seconds REAL, reason TEXT, cost REAL, start REAL);
CREATE TABLE IF NOT EXISTS event(
  run INTEGER REFERENCES run(id), minute REAL, kind TEXT, detail TEXT);
CREATE TABLE IF NOT EXISTS program(
  run INTEGER REFERENCES run(id), number INTEGER, author TEXT, minute REAL,
  source TEXT, solved REAL, f2p REAL, p2p REAL);
"""


def connect() -> sqlite3.Connection:
    DATABASE.parent.mkdir(exist_ok=True)
    database = sqlite3.connect(DATABASE, timeout=60)
    database.executescript(TABLES)
    return database


def query(text: str, *values) -> list[tuple]:
    database = connect()
    rows = database.execute(text, values).fetchall()
    database.close()
    return rows


def store(phase, task, side, repeat, most, make) -> str:
    """One run. It is stored before it starts, with its highest cost, so a crash does
    not hide what it paid. `make` gets the folder of the log."""
    started = datetime.now().isoformat(timespec="seconds")
    logs = ROOT / "runs" / f"{phase}-{task}-{side}-{repeat}-{started}"
    with connect() as database:
        run = database.execute(
            "INSERT INTO run(phase, task, side, repeat, started, most, end, error, "
            "money, wasted, minutes) VALUES(?,?,?,?,?,?,'failed','interrupted',0,?,0)",
            (phase, task, side, repeat, started, most, most),
        ).lastrowid
    database.close()
    result = make(logs).go()
    with connect() as database:
        keys = ("end", "error", "money", "wasted", "minutes")
        database.execute(
            f"UPDATE run SET {', '.join(f'{k} = ?' for k in keys)} WHERE id = {run}",
            [result[k] for k in keys],
        )
        keys = ("agent", "model", "input", "cacheRead", "cacheWrite", "output")
        keys += ("reasoning", "seconds", "reason", "cost", "start")
        database.executemany(
            f"INSERT INTO call VALUES({run},?,?,?,?,?,?,?,?,?,?,?)",
            [[call[k] for k in keys] for call in result["calls"]],
        )
        database.executemany(
            f"INSERT INTO event VALUES({run},?,?,?)",
            [(e.pop("minute"), e.pop("kind"), json.dumps(e)) for e in result["events"]],
        )
        database.executemany(
            f"INSERT INTO program VALUES({run},?,?,?,?,NULL,NULL,NULL)",
            [
                (n, p["author"], p["minute"], p["source"])
                for n, p in enumerate(result["programs"], 1)
            ],
        )
    database.close()
    return (
        f"run {run} {side:6} {task}: {result['end']}, ${result['money']:.3f}, "
        f"{result['minutes']:.1f} min, {len(result['programs'])} programs, "
        f"{len(result['calls'])} calls {result['error'] or ''}"
    )


def play_all(phase: str, jobs: list[tuple], start, parallel: int) -> None:
    """Run what is not finished yet. A failed run is tried again up to two times."""
    for attempt in range(4):
        rows = "SELECT task, side, repeat FROM run WHERE phase = ? AND end != 'failed'"
        done = set(query(rows, phase))
        left = [job for job in jobs if job not in done]
        if left and attempt == 3:
            raise SystemExit(f"{phase} is not complete, {len(left)} runs failed")
        with ThreadPoolExecutor(parallel) as pool:
            for line in pool.map(lambda job: start(phase, *job), left):
                print(line, flush=True)


# The plan


def plan(phase: str, task: str, side: str, repeat: int, most: float) -> str:
    def make(logs):
        return swe_real.Planning(deepswe.load(task), side, MODELS[side], logs, most)

    return store(phase, task, side, repeat, most, make)


def plan_of(task: str) -> tuple[list, float, float]:
    """The modules, and what the plan cost: dollars and minutes."""
    rows = query(
        "SELECT p.source, r.money + r.wasted, r.minutes FROM run r JOIN program p ON "
        "p.run = r.id WHERE r.phase = 'plan' AND r.task = ? AND r.side = ? AND r.end "
        "!= 'failed' ORDER BY r.id, p.number DESC LIMIT 1",
        task,
        PLANNER,
    )
    if not rows:
        raise SystemExit(f"{task} has no plan of {PLANNER}, use the command plan")
    return swe_real.read_plan(rows[0][0]), rows[0][1], rows[0][2]


# The units


def calibrate(phase: str, task: str, side: str, repeat: int, most: float) -> str:
    """A fixed order of jobs, to measure them. Small models also test and repair."""
    small = side == "small"
    models = swe_real.TEN if small else (MODELS[side],) * 3
    # Any scale is right here, if the money is enough.
    scale = swe_real.Scale(1.0, 0.1, dict.fromkeys(models, 0.02 if small else 0.5))

    def make(logs):
        modules, *_ = plan_of(task)
        director = swe_real.Script(small)
        return swe_real.Crew(
            deepswe.load(task), side, logs, most, modules, director, scale, models
        )

    return store(phase, task, side, repeat, most, make)


def scale_of(phase: str) -> swe_real.Scale:
    """Real dollars and tokens in the units of the simulation, from the calibrations
    before the first run of this phase. So all its runs have the same limit."""
    runs = (
        "JOIN run r ON r.id = run WHERE r.phase = 'calibrate' AND r.end != 'failed' "
        "AND r.id < (SELECT coalesce(min(id), 1e9) FROM run WHERE phase = ?)"
    )
    rows = query(f"SELECT detail FROM event {runs} AND kind = 'job'", phase)
    jobs = [json.loads(detail) for (detail,) in rows]
    drafts = [job for job in jobs if job["job"] == "draft" and job["ok"]]
    dollars = {
        model: mean([j["dollars"] for j in drafts if j["model"] == model] or [0])
        for model in MODELS.values()
    }
    # Another provider can have another price. The same tokens count at the present one.
    names = ("input", "cacheRead", "cacheWrite", "output")
    for model in MODELS.values():
        *tokens, paid = query(
            "SELECT total(input), total(cached), total(cache_write), total(output), "
            f"total(cost) FROM call {runs} AND model = ? AND reason != 'stopped'",
            phase,
            model,
        )[0]
        if paid:
            dollars[model] *= price(model, dict(zip(names, tokens, strict=True))) / paid
    missing = [model for model in (FLASH, MIMO, HY4) if not dollars[model]]
    if missing:
        raise SystemExit(f"no drafts of {missing}, use the command calibrate")
    dollar, first = dollars[FLASH] / (PRICE * FIRST), dollars[FLASH] / PRICE
    tokens = median(j["tokens"] for j in drafts if j["model"] != FABLE)
    prices = {model: paid / first for model, paid in dollars.items() if paid}
    return swe_real.Scale(dollar, TOKENS / tokens, prices)


# The sides


def director_of(side: str, repeat: int):
    if side == "greedy":
        return DIRECTORS["greedy"]({k: torch.tensor([v]) for k, v in GREEDY.items()})
    path = ROOT / POLICY.format(repeat % 2)  # the two seeds take turns
    return Learned(load(path, torch.device("cpu")), seed=repeat)


def play(phase: str, task: str, side: str, repeat: int) -> str:
    scale = scale_of(phase)
    most = LIMIT * scale.dollar

    def make(logs):
        if SIDES[side]:
            return Run(deepswe.load(task), side, SIDES[side], logs, most)
        modules, paid, minutes = plan_of(task)
        director = director_of(side, repeat)
        given = {"paid": paid, "minutes": minutes}
        return swe_real.Crew(
            deepswe.load(task), side, logs, most, modules, director, scale, **given
        )

    return store(phase, task, side, repeat, most, make)


# The score


def score(parallel: int) -> None:
    """The official result of each program. The submitted ones are first."""
    rows = query(
        "SELECT p.rowid, p.run, p.number, r.task, p.source, p.number = (SELECT "
        "max(number) FROM program WHERE run = p.run) AS final FROM program p "
        "JOIN run r ON r.id = p.run WHERE p.solved IS NULL AND r.end != 'failed' "
        "AND r.phase NOT IN ('plan', 'calibrate') "
        "ORDER BY final DESC, r.phase, r.repeat, r.task, r.side"
    )

    def one(row):
        place, run, number, task, source, final = row
        result = deepswe.score(task, source)
        values = [result["reward"], result["f2p"], result["p2p"]]
        text = "UPDATE {} SET solved = ?, f2p = ?, p2p = ? WHERE {} = ?"
        with connect() as database:
            database.execute(text.format("program", "rowid"), [*values, place])
            if final:
                database.execute(text.format("run", "id"), [*values, run])
        database.close()
        return f"run {run} {task} {number}{' final' if final else ''}: {values}"

    with ThreadPoolExecutor(parallel) as pool:
        for line in pool.map(one, rows):
            print(line, flush=True)
    with connect() as database:  # no program means no points
        database.execute(
            "UPDATE run SET solved = 0, f2p = 0, p2p = 1 WHERE solved IS NULL AND end "
            "!= 'failed' AND phase NOT IN ('plan', 'calibrate') "
            "AND id NOT IN (SELECT run FROM program)"
        )
    database.close()


def tasks_of(role: str) -> list[str]:
    with (ROOT / "data/deepswe_tasks.csv").open() as file:
        return [row["task"] for row in csv.DictReader(file) if row["role"] == role]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("plan", "calibrate", "play", "score"))
    parser.add_argument("--role", choices=("pilot", "main"))
    parser.add_argument("--task", action="append", help="only these tasks")
    parser.add_argument("--side", action="append", help="only these sides or models")
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--parallel", type=int, default=1)
    parser.add_argument("--most", type=float, default=1.0, help="dollars for a run")
    args = parser.parse_args()
    if args.command == "score":
        return score(args.parallel)
    tasks = args.task or (tasks_of(args.role) if args.role else [])
    if not tasks:
        parser.error("give --role or --task")
    known = {"plan": MODELS, "calibrate": ("small", *MODELS), "play": SIDES}
    usual = {"plan": [PLANNER], "calibrate": ["small"], "play": [*SIDES]}
    tasks = [*dict.fromkeys(tasks)]
    sides = [*dict.fromkeys(args.side or usual[args.command])]
    if not {*sides} <= {*known[args.command]}:
        parser.error(f"--side is one of {', '.join(known[args.command])}")
    jobs = [(t, s, n) for n in range(args.repeats) for s in sides for t in tasks]
    if args.command == "play":
        if not args.role:
            parser.error("play needs --role")
        if not {*tasks} <= {*tasks_of(args.role)}:
            parser.error(f"only {args.role} tasks")
        return play_all(args.role, jobs, play, args.parallel)
    if args.command == "calibrate" and not {*tasks} <= {*tasks_of("pilot")}:
        parser.error("only pilot tasks can set the units")
    start = plan if args.command == "plan" else calibrate
    play_all(args.command, jobs, lambda *job: start(*job, args.most), args.parallel)


if __name__ == "__main__":
    main()
