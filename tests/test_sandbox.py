"""The sandbox for programs that models write. It needs Linux."""

import subprocess
import time
from pathlib import Path

import pytest

from cheap_teams import sandbox


def works() -> bool:
    if not Path("/usr/bin/bwrap").exists():
        return False
    command = sandbox.wrap(["/usr/bin/true"], Path("/tmp"))
    return subprocess.run(command, capture_output=True).returncode == 0


pytestmark = pytest.mark.skipif(
    not works(), reason="needs bubblewrap, and the right to use it"
)


def test_compiles_and_runs(tmp_path):
    code = "#include <bits/stdc++.h>\nint main() { std::regex r; std::cout << 6 * 7; }"
    (tmp_path / "a.cpp").write_text(code)
    result = sandbox.run("g++ -std=c++17 -O2 a.cpp -o a && ./a", tmp_path)
    assert result == "[exit code 0]\n42"
    assert sandbox.run("python3 -c 'print(1)'", tmp_path) == "[exit code 0]\n1\n"


def test_input_is_fast_and_the_stack_is_large(tmp_path):
    code = """#include <iostream>
    int deep(int n) {
      volatile char a[1000];
      a[0] = n;
      return n ? deep(n - 1) + a[0] : 0;
    }
    int main() { long long s = 0, x; while (std::cin >> x) s += x;
      std::cout << s << " " << (deep(100000) != 7); }
    """
    (tmp_path / "a.cpp").write_text(code)
    (tmp_path / "in").write_text("1 " * 5_000_000)
    assert "[exit code 0]" in sandbox.run("g++ -O2 a.cpp -o a", tmp_path)
    assert sandbox.run("./a < in", tmp_path, 4) == "[exit code 0]\n5000000 1"


def test_blocks_escape(tmp_path, monkeypatch, tmp_path_factory):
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
            "ls /mnt/c",  # the Windows drive under WSL
            "echo x > /tmp/x",
            "echo x > /x",
        ):
            assert "[exit code 0]" not in sandbox.run(command, tmp_path), command
        assert other.poll() is None
        other.kill()
    assert not outside.exists()
    assert "do-not-leak" not in sandbox.run("env; ps axeww", tmp_path)


def test_limits(tmp_path):
    assert "stopped after 1 seconds" in sandbox.run("sleep 9", tmp_path, seconds=1)
    eat = "python3 -c 'x = b\"1\" * (600 << 20); import time; time.sleep(9)'"
    assert "of memory" in sandbox.run(eat, tmp_path, memory_mb=300)
    apart = f"setsid {eat} & sleep 9"  # not in the group of the shell
    assert "of memory" in sandbox.run(apart, tmp_path, memory_mb=300)
    long = sandbox.run("yes | head -c 9000000", tmp_path)
    assert len(long) < sandbox.OUTPUT + 100 and "[... cut ...]" in long


def test_the_compiler_can_use_more_memory_than_the_program(tmp_path):
    code = "#include <bits/stdc++.h>\nint main() { std::regex r; std::cout << 1; }"
    (tmp_path / "a.cpp").write_text(code)
    command = "g++ -O2 a.cpp -o a && ./a"
    assert sandbox.run(command, tmp_path, 60, memory_mb=100) == "[exit code 0]\n1"


def test_a_stopped_command_leaves_no_process(tmp_path):
    """Also not one that left its session and its group."""
    sandbox.run("setsid sleep 987 & sleep 9", tmp_path, seconds=1)
    time.sleep(0.5)
    listing = subprocess.run(["ps", "-axo", "args="], capture_output=True, text=True)
    assert "sleep 987" not in listing.stdout.splitlines()


def test_an_agent_can_check_the_certificate_of_a_provider(tmp_path):
    command = ["/usr/bin/openssl", "verify", "-CAfile"]
    command += ["/etc/ssl/certs/ca-certificates.crt"] * 2  # its first one is a root
    result = subprocess.run(sandbox.wrap(command, tmp_path, network=True))
    assert result.returncode == 0
