"""The sandbox for programs that models write. It needs macOS."""

import subprocess
import sys
from pathlib import Path

import pytest

from cheap_teams import sandbox


def works() -> bool:
    if sys.platform != "darwin":
        return False
    command = sandbox.wrap(["/usr/bin/true"], Path("/tmp"))
    return subprocess.run(command, capture_output=True).returncode == 0


pytestmark = pytest.mark.skipif(
    not works(), reason="sandbox-exec needs macOS and cannot run in another sandbox"
)


@pytest.fixture
def folder(tmp_path):
    sandbox.prepare(tmp_path)
    return tmp_path


def test_compiles_and_runs(folder):
    code = "#include <bits/stdc++.h>\nint main() { std::regex r; std::cout << 6 * 7; }"
    (folder / "a.cpp").write_text(code)
    result = sandbox.run("g++ -std=c++17 -O2 a.cpp -o a && ./a", folder)
    assert result == "[exit code 0]\n42"
    assert sandbox.run("python3 -c 'print(1)'", folder) == "[exit code 0]\n1\n"


def test_input_is_fast_and_the_stack_is_large(folder):
    code = """#include <iostream>
    int deep(int n) {
      volatile char a[1000];
      a[0] = n;
      return n ? deep(n - 1) + a[0] : 0;
    }
    int main() { long long s = 0, x; while (std::cin >> x) s += x;
      std::cout << s << " " << (deep(100000) != 7); }
    """
    (folder / "a.cpp").write_text(code)
    (folder / "in").write_text("1 " * 5_000_000)
    assert "[exit code 0]" in sandbox.run("g++ -O2 a.cpp -o a", folder)
    assert sandbox.run("./a < in", folder, 4) == "[exit code 0]\n5000000 1"


def test_blocks_escape(folder, monkeypatch, tmp_path_factory):
    monkeypatch.setenv("SECRET_KEY", "do-not-leak")
    outside = tmp_path_factory.mktemp("outside") / "x"
    other_agent = tmp_path_factory.mktemp("agent") / "main.cpp"
    other_agent.write_text("secret")
    with subprocess.Popen(["/bin/sleep", "60"]) as other:
        for command in (
            "curl -s -m 5 http://1.1.1.1",
            f"echo x > {outside}",
            f"ls {Path.home()}",
            f"cat {other_agent}",
            f"ls {other_agent.parent}",
            f"kill -9 {other.pid}",
        ):
            assert "[exit code 0]" not in sandbox.run(command, folder), command
        assert other.poll() is None
        other.kill()
    assert not outside.exists()
    assert "do-not-leak" not in sandbox.run("env; ps -Eww -ax", folder)


def test_limits(folder):
    assert "stopped after 1 seconds" in sandbox.run("sleep 9", folder, seconds=1)
    eat = "python3 -c 'x = b\"1\" * (600 << 20); import time; time.sleep(9)'"
    assert "of memory" in sandbox.run(eat, folder, memory_mb=300)
    long = sandbox.run("yes | head -c 9000000", folder)
    assert len(long) < sandbox.OUTPUT + 100 and "[... cut ...]" in long
