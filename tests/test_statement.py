"""The problem statements that the models read."""

import csv
import re

import pytest

from cheap_teams import statement
from cheap_teams.scorer import DATA

EXTRA = "COCI-2025-CONTEST_#1-uciteljica"


def test_images_go_and_an_open_block_is_closed():
    text = "![Logo](a.jpeg)\n[![B](b.jpeg)](b.jpeg)\n![][0]\nSum\n```\n1\n\n[0]: c.jpeg"
    assert statement.clean("p", text) == "Sum\n```\n1\n```"


def test_a_changed_dataset_stops_the_run(monkeypatch):
    monkeypatch.setitem(statement.CORRECTIONS, "p", [("K < 4", "K <= 4")])
    assert statement.clean("p", "1 < K < 4") == "1 < K <= 4"
    for text in ("K <= 4", "K < 4, K < 4"):
        with pytest.raises(ValueError, match="K < 4"):
            statement.clean("p", text)


@pytest.mark.skipif(
    not (DATA / "problems.parquet").exists(), reason="needs the benchmark"
)
def test_the_corrections_fit_the_real_statements():
    import pyarrow.parquet as parquet

    rows = parquet.read_table(DATA / "problems.parquet").to_pylist()
    raw = {row["problem_id"]: row["problem_statement"] for row in rows}
    with (DATA.parent / "problems.csv").open() as file:
        names = [row["problem_id"] for row in csv.DictReader(file)]
    assert set(statement.CORRECTIONS) <= {*names, EXTRA}
    for name in [*names, EXTRA]:
        text = statement.clean(name, raw[name])
        assert text.count("```") % 2 == 0
        # Nothing may tell the contest, or point to a page or a picture.
        assert not re.search(
            r"http|\.jpeg|!\[|BOI 2025|NOI 2024|Canadian|Croatian Open|TOURNAMENT",
            text,
        ), name
