"""Choose the problems of the real test and write data/problems.csv.

Needs problems.parquet, tests_2024.parquet and tests_2025.parquet of LiveOIBench in
data/liveoibench/, and one folder for each problem in data/liveoibench/references/
with a correct program (solution.cpp) and the place where it came from (source.txt).
Run it outside another sandbox: `uv run python scripts/select_problems.py`.
"""

import csv
import json
import time
from concurrent.futures import ProcessPoolExecutor

import pyarrow.parquet as pq

from cheap_teams.scorer import DATA, PROBLEMS, prepare, score

CSV = DATA.parent / "problems.csv"
PILOT = (3, 9, 15, 21)
MAIN = 20

# The dataset has no checker, so a second right answer would get no points.
SEVERAL = "the statement accepts several right answers"
EXCLUDED = {
    "BOI-2025-contest-tou": SEVERAL,
    "COCI-2024-CONTEST_#5-bitovi": SEVERAL,
    "COCI-2025-CONTEST_#4-cipele": "no reference solution found",
    "EGOI-2024-contest-makethemmeet": SEVERAL,
    "IATI-2024-senior-travel": "the tests in the dataset have no answers",
    "NOINordic-2024-contest-chairgame": SEVERAL,
    "OOI-2024-qualification-Ultrafast_train": SEVERAL,
    "RMI-2024-contest-Choose_Interval": SEVERAL,
    "RMI-2024-contest-Octagon": "no reference solution found",
}


def candidates() -> list[dict]:
    """All problems that meet the rule of the design, in the order of the design."""
    subtasks = {}
    for year in (2025, 2024):
        file = DATA / f"tests_{year}.parquet"
        for row in pq.read_table(file, columns=["problem_id", "subtasks"]).to_pylist():
            subtasks[row["problem_id"]] = json.loads(row["subtasks"])
    found = []
    for row in pq.read_table(DATA / "problems.parquet").to_pylist():
        row["subtasks"] = subtasks.get(row["problem_id"], {})
        scored = sum(part["score"] > 0 for part in row["subtasks"].values())
        if (
            row["difficulty"] >= 24
            and row["task_type"] == "batch"
            and not row["grader_code"]
            and not row["evaluation_script"]
            and 3 <= scored <= 8
        ):
            row["year"] = int(row["problem_id"].split("-")[1])
            found.append(row)
    return sorted(
        found, key=lambda row: (-row["year"], -row["difficulty"], row["problem_id"])
    )


def extract(rows: list[dict]) -> None:
    """Write the tests of the problems in the folders that the evaluator reads."""
    missing = {
        row["problem_id"]: row
        for row in rows
        if not (PROBLEMS / row["problem_id"] / "problem.json").exists()
    }
    for year in {row["year"] for row in missing.values()}:
        file = pq.ParquetFile(DATA / f"tests_{year}.parquet", pre_buffer=False)
        # One row at a time, because the file does not fit in memory.
        for batch in file.iter_batches(batch_size=1, columns=["problem_id", "tests"]):
            row = missing.get(batch["problem_id"][0].as_py())
            if row is None:
                continue
            folder = PROBLEMS / row["problem_id"]
            (folder / "tests").mkdir(parents=True, exist_ok=True)
            for name, test in json.loads(batch["tests"][0].as_py()).items():
                (folder / "tests" / f"{name}.in").write_text(test["input"])
                (folder / "tests" / f"{name}.out").write_text(test["output"])
            (folder / "subtasks.json").write_text(json.dumps(row["subtasks"]))
            limits = {key: row[key] for key in ("time_limit", "memory_limit")}
            (folder / "problem.json").write_text(json.dumps(limits))


def check(problem_id: str) -> tuple[float, float]:
    """Points of the reference solution, and the seconds of the scoring."""
    source = (DATA / "references" / problem_id / "solution.cpp").read_text()
    start = time.monotonic()
    return score(problem_id, source), time.monotonic() - start


def main() -> None:
    rows = []
    for row in candidates():
        reason = EXCLUDED.get(row["problem_id"])
        if reason:
            print(f"{row['problem_id']}: dropped, {reason}")
        else:
            rows.append(row)
    extract(rows)
    prepare()
    with ProcessPoolExecutor(4) as pool:
        checks = list(pool.map(check, [row["problem_id"] for row in rows]))
    good = []
    for row, (points, seconds) in zip(rows, checks, strict=True):
        print(f"{row['problem_id']}: {points:g} points, {seconds:.0f} s")
        if points == 100:
            good.append(row)
    roles = ["pilot" if place in PILOT else "" for place in range(1, len(good) + 1)]
    free = [index for index, role in enumerate(roles) if not role]
    for count, index in enumerate(free):
        roles[index] = "main" if count < MAIN else "spare"
    with CSV.open("w", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow("problem_id role place difficulty year reference".split())
        for place, (row, role) in enumerate(zip(good, roles, strict=True), 1):
            source = DATA / "references" / row["problem_id"] / "source.txt"
            values = row["problem_id"], role, place, row["difficulty"], row["year"]
            writer.writerow([*values, source.read_text().strip()])


if __name__ == "__main__":
    main()
