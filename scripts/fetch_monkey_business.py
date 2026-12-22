# /// script
# requires-python = ">=3.11"
# dependencies = ["huggingface_hub>=1", "pyarrow>=20"]
# ///
"""Count passes per problem in the Monkey Business dataset (Brown et al., 2024).

Reads only the pass flags and stores only the counts. No model text reaches the disk.
Usage: uv run scripts/fetch_monkey_business.py OUTPUT.csv [TASK_MODEL ...]
"""

import csv
import io
import re
import sys
from concurrent.futures import ThreadPoolExecutor

import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem

REPO = "datasets/ScalingIntelligence/monkey_business"
REVISION = "a9f8f73bcd6948a57ed922cba4e48062ef95f553"
PARQUET = [
    "CodeContests_Llama-3-70B-Instruct",
    "CodeContests_Llama-3-8B-Instruct",
    "GSM8K_Llama-3-70B-Instruct",
    "GSM8K_Llama-3-8B-Instruct",
    "MATH_Gemma-2B",
    "MATH_Gemma-7B",
    "MATH_Llama-3-70B-Instruct",
    "MATH_Llama-3-8B",
    "MATH_Llama-3-8B-Instruct",
    "MiniF2F-MATH_Llama-3-70B-Instruct",
    "MiniF2F-MATH_Llama-3-8B-Instruct",
]
# These have no Parquet copy, so the whole JSON file streams through memory.
JSON = ["CodeContests_Gemma-2B", "CodeContests_Gemma-7B", "CodeContests_Llama-3-8B"]


def from_parquet(name):
    path = f"{REPO}@refs%2Fconvert%2Fparquet/{name}/test/0000.parquet"
    with HfFileSystem().open(path) as file:
        table = pq.ParquetFile(file).read(columns=["orig_dset_idx", "is_corrects"])
    for row in table.to_pylist():
        yield row["orig_dset_idx"], sum(row["is_corrects"]), len(row["is_corrects"])


def from_json(name):
    """Read the indented JSON line by line: one flag or one field on each line."""
    path = f"{REPO}@{REVISION}/{name}.json"
    flags = None
    with HfFileSystem().open(path, block_size=2**22) as file:
        for line in io.BufferedReader(file, 2**20):
            if line.startswith(b'    "is_corrects": ['):
                passes = attempts = 0
                flags = True
            elif flags and line.startswith(b"    ]"):
                flags = False
            elif flags:
                passes += b"true" in line
                attempts += 1
            elif match := re.match(rb'    "orig_dset_idx": (\d+)', line):
                yield int(match[1]), passes, attempts


def count(name):
    rows = sorted((from_json if name in JSON else from_parquet)(name))
    task, model = name.split("_", 1)
    print(name, len(rows), "problems", file=sys.stderr, flush=True)
    return [(task, model, *row) for row in rows]


def main():
    output, *names = sys.argv[1:]
    names = names or PARQUET + JSON
    if unknown := set(names) - set(PARQUET + JSON):
        sys.exit(f"Unknown files: {sorted(unknown)}")
    with ThreadPoolExecutor(4) as pool:
        rows = sorted(row for part in pool.map(count, names) for row in part)
    with open(output, "w", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(["task", "model", "problem", "passes", "attempts"])
        writer.writerows(rows)


if __name__ == "__main__":
    main()
