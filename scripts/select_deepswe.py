"""Select the large tasks of DeepSWE, and check each one on this computer. It needs
Docker, makes no paid call, and writes data/deepswe_tasks.csv.

    uv run --locked python scripts/select_deepswe.py
"""

import csv
import re
import subprocess
import tomllib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from cheap_teams import deepswe

ROOT = Path(__file__).resolve().parents[1]
REPOSITORY = "https://github.com/datacurve-ai/deep-swe"
COMMIT = "0b9fabbb63b9104d678fe965e1632f2dd9eaa2ea"
NO_SOURCE = re.compile(r"test|spec|\.md$|snap|lock|docs?/|change")
# Source files that the reference solution changes. Tasks with many files of at least
# LINES new lines are for the main test, and the others for the pilot.
FILES, LINES, MAIN_FILES = 10, 10, 8
PARALLEL = 3  # each check can use 4 GB of memory


def role(solution: str) -> str | None:
    sizes = []
    for part in re.split(r"^diff --git ", solution, flags=re.M)[1:]:
        if not NO_SOURCE.search(re.match(r"a/(\S+)", part)[1]):
            sizes.append(len(re.findall(r"^\+(?!\+\+)", part, re.M)))
    if len(sizes) < FILES:
        return None
    large = sum(size >= LINES for size in sizes)
    return "main" if large >= MAIN_FILES else "pilot"


def check(name: str) -> str | None:
    """Why this task cannot be used: the reference solution must pass, and the project
    without a change must fail."""
    image = deepswe.load(name).image
    if subprocess.run(
        ["docker", "image", "inspect", image], capture_output=True
    ).returncode:
        subprocess.run(["docker", "pull", "--quiet", image], check=True)
    try:
        right, empty = deepswe.score(name, solution(name)), deepswe.score(name, "")
    except RuntimeError as error:
        return str(error)
    if right["reward"] != 1 or empty["reward"] != 0:
        return f"solution {right}, no change {empty}"


def solution(name: str) -> str:
    path = deepswe.TASKS / name / "solution/solution.patch"
    return path.read_text(errors="replace")


def main() -> None:
    folder = deepswe.TASKS.parent
    if not folder.exists():
        subprocess.run(["git", "clone", "--quiet", REPOSITORY, folder], check=True)
        subprocess.run(["git", "checkout", "-q", COMMIT], cwd=folder, check=True)
    names = sorted(p.parent.name for p in deepswe.TASKS.glob("*/task.toml"))
    roles = {name: role(solution(name)) for name in names}
    names = sorted((n for n in names if roles[n]), key=lambda n: (roles[n], n))
    with ThreadPoolExecutor(PARALLEL) as pool:
        problems = dict(zip(names, pool.map(check, names), strict=True))
    with (ROOT / "data/deepswe_tasks.csv").open("w", newline="") as file:
        rows = csv.writer(file, lineterminator="\n")
        rows.writerow(["task", "role", "language"])
        for name, problem in problems.items():
            print(f"{name}: {problem or 'ok'}", flush=True)
            data = tomllib.loads((deepswe.TASKS / name / "task.toml").read_text())
            if not problem:
                rows.writerow([name, roles[name], data["metadata"]["language"]])


if __name__ == "__main__":
    main()
