"""Draw the tasks of the DeepSWE test, and check each one on this computer. It needs
Docker, makes no paid call, and writes data/deepswe_tasks.csv.

    uv run --locked python scripts/select_deepswe.py
"""

import csv
import random
import subprocess
import tomllib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from cheap_teams import deepswe

ROOT = Path(__file__).resolve().parents[1]
REPOSITORY = "https://github.com/datacurve-ai/deep-swe"
COMMIT = "0b9fabbb63b9104d678fe965e1632f2dd9eaa2ea"
SEED, ROLES = 0, ("pilot",) * 4 + ("main",) * 20 + ("wave 2",) * 6
PARALLEL = 3  # each check can use 4 GB of memory


def check(name: str) -> str | None:
    """Why this task cannot be used: the reference solution must pass, and the project
    without a change must fail."""
    image = deepswe.load(name).image
    if subprocess.run(
        ["docker", "image", "inspect", image], capture_output=True
    ).returncode:
        subprocess.run(["docker", "pull", "--quiet", image], check=True)
    solution = (deepswe.TASKS / name / "solution/solution.patch").read_text()
    try:
        right, empty = deepswe.score(name, solution), deepswe.score(name, "")
    except RuntimeError as error:
        return str(error)
    if right["reward"] != 1 or empty["reward"] != 0:
        return f"solution {right}, no change {empty}"


def main() -> None:
    folder = deepswe.TASKS.parent
    if not folder.exists():
        subprocess.run(["git", "clone", "--quiet", REPOSITORY, folder], check=True)
        subprocess.run(["git", "checkout", "-q", COMMIT], cwd=folder, check=True)
    names = sorted(p.parent.name for p in deepswe.TASKS.glob("*/task.toml"))
    order, chosen = random.Random(SEED).sample(names, len(names)), []
    with ThreadPoolExecutor(PARALLEL) as pool:
        while len(chosen) < len(ROLES):
            batch = [order.pop(0) for _ in range(len(ROLES) - len(chosen))]
            for name, problem in zip(batch, pool.map(check, batch), strict=True):
                print(f"{name}: {problem or 'ok'}", flush=True)
                if not problem:
                    chosen.append(name)
    with (ROOT / "data/deepswe_tasks.csv").open("w", newline="") as file:
        rows = csv.writer(file, lineterminator="\n")
        rows.writerow(["task", "role", "language"])
        for name, role in zip(chosen, ROLES, strict=True):
            data = tomllib.loads((deepswe.TASKS / name / "task.toml").read_text())
            rows.writerow([name, role, data["metadata"]["language"]])


if __name__ == "__main__":
    main()
