import json

import pytest
from test_sandbox import works

from cheap_teams import scorer

if not works() or not scorer.EVALUATOR.exists():
    pytest.skip("needs bubblewrap and the evaluator", allow_module_level=True)

ADD = "#include <bits/stdc++.h>\nint main() { long long a, b; std::cin >> a >> b; %s }"
SUM = "std::cout << a + b;"


@pytest.fixture(autouse=True)
def problem(tmp_path, monkeypatch):
    """Print a + b. Subtask 1 has small numbers, and subtask 2 has all tests."""
    tests = tmp_path / "sum" / "tests"
    tests.mkdir(parents=True)
    for name, a, b in [("1", 1, 2), ("2", 3, 4), ("3", 10**12, 1)]:
        (tests / f"{name}.in").write_text(f"{a} {b}\n")
        (tests / f"{name}.out").write_text(f"{a + b}\n")
    subtasks = {
        "0": {"score": 20, "testcases": ["1", "2"]},
        "1": {"score": 30, "testcases": ["1", "2", "3"]},
    }
    (tests.parent / "subtasks.json").write_text(json.dumps(subtasks))
    limits = {"time_limit": 0.5, "memory_limit": 64}
    (tests.parent / "problem.json").write_text(json.dumps(limits))
    monkeypatch.setattr(scorer, "PROBLEMS", tmp_path)


@pytest.mark.parametrize(
    ("body", "points"),
    [
        pytest.param(SUM, 100, id="full"),
        pytest.param("std::cout << int(a + b);", 40, id="partial"),
        pytest.param("std::cout << a - b;", 0, id="wrong"),
        pytest.param("while (a) b++; " + SUM, 0, id="timeout"),
        # The limit is 0.5 seconds, and the evaluator allows 20% more.
        pytest.param("while (clock() < 0.8 * CLOCKS_PER_SEC); " + SUM, 0, id="late"),
        pytest.param("while (clock() < 0.3 * CLOCKS_PER_SEC); " + SUM, 100, id="slow"),
        pytest.param('for (;;) puts("1");', 0, id="endless output"),
        pytest.param(
            "std::vector<char> v(200 << 20, 1); for (int i = 0; i < 100; i++)"
            " for (auto& c : v) c += i; std::cout << a + b + 0 * v[a];",
            0,
            id="memory",
        ),
        pytest.param("not C++", 0, id="does not compile"),
    ],
)
def test_score(body, points):
    assert scorer.score("sum", ADD % body) == points


def test_a_failed_subtask_does_not_change_the_next_one():
    """Subtask 0 stops at test 1, but test 2 must still run for subtask 1."""
    folder = scorer.PROBLEMS / "sum"
    subtasks = {
        "0": {"score": 20, "testcases": ["1", "2"]},
        "1": {"score": 30, "testcases": ["2", "3"]},
    }
    (folder / "subtasks.json").write_text(json.dumps(subtasks))
    program = ADD % ("std::cout << (a == 1 ? 0 : a + b);")
    assert scorer.score("sum", program) == 60


def test_a_program_cannot_keep_a_file_for_the_next_test():
    keep = 'std::string me(argv[0]); me = me.substr(0, me.rfind("/")) + "/kept";'
    keep += "if (!std::ifstream(me)) " + SUM + "std::ofstream(me) << 1;"
    program = (ADD % keep).replace("main()", "main(int, char** argv)")
    assert scorer.score("sum", program) == 100


def test_cin_and_scanf_read_the_same_input():
    program = 'long long c; scanf("%lld", &c); std::string s; char d;'
    program += "std::cin >> d; std::cin.putback(d); std::getline(std::cin, s);"
    program += 'if (c == 5 && s == "xy z" && !(std::cin >> s) && std::cin.eof())'
    folder = scorer.PROBLEMS / "sum" / "tests"
    for file in folder.glob("*.in"):
        file.write_text(file.read_text() + " 5\nxy z\n")
    assert scorer.score("sum", ADD % (program + SUM)) == 100


def test_no_network_and_no_writes(tmp_path):
    """Each program gives the right answer only if the sandbox lets it out."""
    target = tmp_path / "leak"
    write = f'std::ofstream f("{target}"); if (f << 1 << std::flush) {SUM}'
    assert scorer.score("sum", ADD % write) == 0
    assert not target.exists()
    connect = (
        "sockaddr_in s{}; s.sin_family = AF_INET; s.sin_port = htons(53);"
        'inet_pton(AF_INET, "1.1.1.1", &s.sin_addr);'
        "if (!connect(socket(AF_INET, SOCK_STREAM, 0), (sockaddr*)&s, sizeof s))" + SUM
    )
    header = "#include <arpa/inet.h>\n#include <sys/socket.h>\n"
    assert scorer.score("sum", header + ADD % connect) == 0
