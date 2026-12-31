"""The real test. Every command except `score` makes paid API calls.

    uv run --locked --env-file .env python scripts/run_test.py one --side rl \
        --problem COCI-2025-CONTEST_#5-autobus
    uv run --locked --env-file .env python scripts/run_test.py pilot
    uv run --locked --env-file .env python scripts/run_test.py blocks
    uv run --locked --env-file .env python scripts/run_test.py deepswe --role "wave 2"
    uv run --locked python scripts/run_test.py score
"""

import argparse
import csv
import json
import sqlite3
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import pyarrow.parquet as parquet

from cheap_teams import arena, deepswe, ppo, scorer, statement, team

ROOT = Path(__file__).resolve().parents[1]
DATABASE = ROOT / "results/results.sqlite"
CAP, BLOCKS, BLOCK_MONEY, PARALLEL = 100.0, 3, 30.0, 12
PROBLEMS = {"pilot": 4, "main": 20}
SCORE_HOURS = 12  # for the programs that were not submitted
SIDES = (*team.ALONE, *team.TEAMS)  # for `one`
MAIN_SIDES = ("gpt", "solo", "rl")  # for the pilot and the blocks
PILOT = "pilot 2"  # the runs of the first design have the name "pilot"
DEEPSWE = "deepswe"  # the start of the phase names of the software tasks
# Dollars for each role, with the models of the school at public prices.
DEEPSWE_CAPS = {"pilot": 10.0, "wave 2": 25.0}
# The sides of one step, and how many of their runs fit in the memory at the same time.
# The cap can stop the last ones, so the two sides that we need most are first. The
# expensive sides play one run at a time, because each run reserves its whole limit.
DEEPSWE_STEPS = (("solo", 3), ("rl", 1), ("gpt", 1), ("pro", 1))
# What one job uses, from the first real runs. The pilot replaces these numbers.
ESTIMATES = team.Estimates(**arena.typical_use())
TABLES = """
CREATE TABLE IF NOT EXISTS run(
  id INTEGER PRIMARY KEY, phase TEXT, problem TEXT, side TEXT, repeat INTEGER,
  started TEXT, end TEXT, error TEXT, money REAL, wasted REAL, minutes REAL,
  score REAL);
CREATE TABLE IF NOT EXISTS call(
  run INTEGER REFERENCES run(id), agent TEXT, model TEXT, input INTEGER,
  cached INTEGER, cache_write INTEGER, output INTEGER, reasoning INTEGER,
  seconds REAL, reason TEXT, cost REAL, start REAL);
CREATE TABLE IF NOT EXISTS event(
  run INTEGER REFERENCES run(id), minute REAL, kind TEXT, detail TEXT);
CREATE TABLE IF NOT EXISTS program(
  run INTEGER REFERENCES run(id), number INTEGER, author TEXT, source TEXT,
  score REAL);
"""


def connect() -> sqlite3.Connection:
    DATABASE.parent.mkdir(exist_ok=True)
    database = sqlite3.connect(DATABASE, timeout=60)
    database.executescript(TABLES)
    return database


def load(problem: str) -> team.Problem:
    path = ROOT / "data/liveoibench/problems.parquet"
    rows = parquet.read_table(path, filters=[("problem_id", "=", problem)]).to_pylist()
    if not rows:
        raise SystemExit(f"unknown problem {problem!r}")
    row = rows[0]
    limits = f"Limits: {row['time_limit']} s, {row['memory_limit']} MB of memory."
    text = statement.clean(problem, row["problem_statement"])
    return team.Problem(problem, f"{text}\n\n{limits}", int(row["memory_limit"]))


def play(phase: str, problem: str, side: str, repeat: int) -> str:
    """One run. It is stored before it starts, with its highest cost, so a crash or a
    second process cannot pass the cap."""
    software = phase.startswith(DEEPSWE)
    task, director = (deepswe.load if software else load)(problem), {}
    if side in team.TEAMS:
        rule = ppo.rule(ppo.load_rule(ROOT / "results/rule.npz"))
        fixed = arena.WORKER_ROUTINES[arena.FIXED]
        director = {"controller": rule if side == "rl" else fixed, "rule": rule}
        director["estimates"] = deepswe.estimates() if software else ESTIMATES
    kind = deepswe.Run if software else team.Run
    # The limit of the class, because the run starts its clock when it is made.
    most = team.MONEY * (kind.scale[0] if software else 1)
    started = datetime.now().isoformat(timespec="seconds")
    logs = ROOT / "runs" / f"{phase}-{problem}-{side}-{repeat}-{started}"
    with connect() as database:
        database.execute("BEGIN IMMEDIATE")
        query = "SELECT total(money + wasted) FROM run"
        total = database.execute(query).fetchone()[0]
        if total + most > CAP:
            raise SystemExit(f"stopped before the cap: ${total:.2f} spent")
        if software:
            total = database.execute(f"{query} WHERE phase = ?", [phase]).fetchone()[0]
            if total + most > DEEPSWE_CAPS[phase.removeprefix(DEEPSWE).strip()]:
                raise SystemExit(f"stopped before the cap of {phase}: ${total:.2f}")
        run = database.execute(
            "INSERT INTO run VALUES(NULL,?,?,?,?,?,'failed','interrupted',0,?,0,NULL)",
            (phase, problem, side, repeat, started, most),
        ).lastrowid
    database.close()
    result = kind(task, side, logs, **director).go()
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
            f"INSERT INTO program VALUES({run},?,?,?,NULL)",
            [
                (n, p["author"], p["source"])
                for n, p in enumerate(result["programs"], 1)
            ],
        )
    database.close()
    return (
        f"{side:6} {problem}: {result['end']}, ${result['money']:.4f}, "
        f"{result['minutes']:.1f} min, {len(result['programs'])} programs, "
        f"{len(result['calls'])} calls {result['error'] or ''}"
    )


def spent(phase: str | None = None) -> float:
    database = connect()
    where = "" if phase is None else "WHERE phase = ?"
    total = database.execute(
        f"SELECT total(money + wasted) FROM run {where}", [phase] if phase else []
    ).fetchone()[0]
    database.close()
    return total


def play_all(phase: str, jobs: list[tuple], parallel: int = PARALLEL) -> None:
    """Run what is not finished yet. A failed run is tried again up to two times, but
    not a run of GPT, because of its price."""
    for attempt in range(4):
        database = connect()
        query = "SELECT problem, side, repeat FROM run WHERE phase = ? "
        query += "AND (end != ? OR side = 'gpt')"
        done = set(database.execute(query, (phase, "failed")))
        database.close()
        left = [job for job in jobs if job not in done]
        if left and attempt == 3:
            raise SystemExit(f"{phase} is not complete, {len(left)} runs failed")
        with ThreadPoolExecutor(parallel) as pool:
            for line in pool.map(lambda job: play(phase, *job), left):
                print(line, flush=True)


def problems(role: str) -> list[str]:
    with (ROOT / "data/problems.csv").open() as file:
        names = [r["problem_id"] for r in csv.DictReader(file) if r["role"] == role]
    if len(set(names)) != PROBLEMS[role]:
        raise SystemExit(f"problems.csv needs {PROBLEMS[role]} {role} problems")
    return names


def play_deepswe(role: str, side: str | None, task: str | None) -> None:
    """Every side once on each task of a role, or only the given side. A given task
    can have another role: wave 2 plays the tasks of the pilot again."""
    with (ROOT / "data/deepswe_tasks.csv").open() as file:
        roles = {r["task"]: r["role"] for r in csv.DictReader(file)}
    if task and task not in roles:
        raise SystemExit(f"{task} is not in deepswe_tasks.csv")
    tasks = [task] if task else [t for t in roles if roles[t] == role]
    for name, parallel in DEEPSWE_STEPS:
        if side in (None, name):
            jobs = [(t, name, 0) for t in tasks]
            play_all(f"{DEEPSWE} {role}", jobs, parallel)


def points_of(run: int, phase: str, problem: str, source: str) -> float | None:
    """The official score from 0 to 100, or None if its tests are not here."""
    if phase.startswith(DEEPSWE):
        result = deepswe.score(problem, source)
        print(f"run {run} {problem}: {json.dumps(result)}")
        return 100.0 * result["reward"]
    if (scorer.PROBLEMS / problem / "problem.json").exists():
        return scorer.score(problem, source)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = ("one", "pilot", "blocks", "deepswe", "score")
    parser.add_argument("command", choices=commands)
    parser.add_argument("--role", choices=DEEPSWE_CAPS)
    parser.add_argument("--side", choices=SIDES)
    parser.add_argument("--problem")
    args = parser.parse_args()
    if args.command == "one":
        if not args.side or not args.problem:
            parser.error("one needs --side and --problem")
        print(play("one", args.problem, args.side, 0))
    elif args.command == "pilot":
        play_all(PILOT, [(p, s, 0) for p in problems("pilot") for s in MAIN_SIDES])
    elif args.command == "deepswe":
        if not args.role:
            parser.error("deepswe needs --role")
        play_deepswe(args.role, args.side, args.problem)
    elif args.command == "blocks":
        for block in range(1, BLOCKS + 1):
            name = f"block {block}"
            dearest = max((spent(f"block {b}") for b in range(1, block)), default=0)
            need = 1.25 * dearest if dearest else BLOCK_MONEY
            if not spent(name) and CAP - spent() < need:
                print(f"{name} does not fit: ${CAP - spent():.2f} left, ${need:.2f}")
                break
            sides = [s for s in MAIN_SIDES if s != "gpt" or block == 1]
            jobs = [(p, s, block) for p in problems("main") for s in sides]
            play_all(name, jobs)
    else:
        database = connect()
        rows = database.execute(
            "SELECT p.rowid, p.run, r.phase, r.problem, p.source, p.number = (SELECT "
            "max(number) FROM program WHERE run = p.run) AS final FROM program p "
            "JOIN run r ON r.id = p.run WHERE p.score IS NULL AND r.end != 'failed' "
            # The sides take turns, so a stop leaves about the same number of each.
            "ORDER BY final DESC, r.phase, r.repeat, r.problem, r.side"
        ).fetchall()
        stop = None
        for row, run, phase, problem, source, final in rows:
            if not final:
                stop = stop or time.monotonic() + SCORE_HOURS * 3600
                if time.monotonic() > stop:
                    break
            points = points_of(run, phase, problem, source)
            if points is None:
                print(f"run {run} {problem}: no tests, see select_problems.py")
                continue
            with database:
                database.execute(
                    "UPDATE program SET score = ? WHERE rowid = ?", (points, row)
                )
                if final:
                    query = "UPDATE run SET score = ? WHERE id = ?"
                    database.execute(query, (points, run))
            print(f"run {run} {problem}: {points:.1f}{' final' if final else ''}")
        with database:  # no program means no points
            database.execute(
                "UPDATE run SET score = 0 WHERE score IS NULL AND end != 'failed' "
                "AND id NOT IN (SELECT run FROM program)"
            )


if __name__ == "__main__":
    main()
