"""The real test. Every command except `score` makes paid API calls.

    uv run --locked --env-file .env python scripts/run_test.py one --side rl \
        --problem COCI-2025-CONTEST_#5-autobus
    uv run --locked --env-file .env python scripts/run_test.py pilot
    uv run --locked --env-file .env python scripts/run_test.py blocks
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

from cheap_teams import arena, ppo, scorer, statement, team

ROOT = Path(__file__).resolve().parents[1]
DATABASE = ROOT / "results/results.sqlite"
CAP, BLOCKS, BLOCK_MONEY, PARALLEL = 100.0, 3, 30.0, 12
PROBLEMS = {"pilot": 4, "main": 20}
SCORE_HOURS = 12  # for the programs that were not submitted
SIDES = team.ALONE + team.TEAMS  # for `one`
MAIN_SIDES = (*team.ALONE, "rl")  # for the pilot and the blocks
PILOT = "pilot 2"  # the runs of the first design have the name "pilot"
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
    task, director = load(problem), {}
    if side in team.TEAMS:
        rule = ppo.rule(ppo.load_rule(ROOT / "results/rule.npz"))
        fixed = arena.WORKER_ROUTINES[arena.FIXED]
        director = {"controller": rule if side == "rl" else fixed, "rule": rule}
        director["estimates"] = ESTIMATES
    started = datetime.now().isoformat(timespec="seconds")
    logs = ROOT / "runs" / f"{phase}-{problem}-{side}-{repeat}-{started}"
    with connect() as database:
        database.execute("BEGIN IMMEDIATE")
        query = "SELECT total(money + wasted) FROM run"
        total = database.execute(query).fetchone()[0]
        if total + team.MONEY > CAP:
            raise SystemExit(f"stopped before the cap: ${total:.2f} spent")
        run = database.execute(
            "INSERT INTO run VALUES(NULL,?,?,?,?,?,'failed','interrupted',0,?,0,NULL)",
            (phase, problem, side, repeat, started, team.MONEY),
        ).lastrowid
    database.close()
    result = team.Run(task, side, logs, **director).go()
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


def play_all(phase: str, jobs: list[tuple]) -> None:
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
        with ThreadPoolExecutor(PARALLEL) as pool:
            for line in pool.map(lambda job: play(phase, *job), left):
                print(line, flush=True)


def problems(role: str) -> list[str]:
    with (ROOT / "data/problems.csv").open() as file:
        names = [r["problem_id"] for r in csv.DictReader(file) if r["role"] == role]
    if len(set(names)) != PROBLEMS[role]:
        raise SystemExit(f"problems.csv needs {PROBLEMS[role]} {role} problems")
    return names


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("one", "pilot", "blocks", "score"))
    parser.add_argument("--side", choices=SIDES)
    parser.add_argument("--problem")
    args = parser.parse_args()
    if args.command == "one":
        if not args.side or not args.problem:
            parser.error("one needs --side and --problem")
        print(play("one", args.problem, args.side, 0))
    elif args.command == "pilot":
        play_all(PILOT, [(p, s, 0) for p in problems("pilot") for s in MAIN_SIDES])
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
            "SELECT p.rowid, p.run, r.problem, p.source, p.number = (SELECT "
            "max(number) FROM program WHERE run = p.run) AS final FROM program p "
            "JOIN run r ON r.id = p.run WHERE p.score IS NULL AND r.end != 'failed' "
            # The sides take turns, so a stop leaves about the same number of each.
            "ORDER BY final DESC, r.phase, r.repeat, r.problem, r.side"
        ).fetchall()
        stop = None
        for row, run, problem, source, final in rows:
            if not final:
                stop = stop or time.monotonic() + SCORE_HOURS * 3600
                if time.monotonic() > stop:
                    break
            if not (scorer.PROBLEMS / problem / "problem.json").exists():
                print(f"run {run} {problem}: no tests, see select_problems.py")
                continue
            points = scorer.score(problem, source)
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
