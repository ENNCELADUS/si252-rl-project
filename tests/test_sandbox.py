"""The sandbox for the agent program. It needs Linux."""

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


def code(command, folder):
    line = sandbox.wrap(["/bin/bash", "-c", command], folder)
    return subprocess.run(line, cwd=folder, capture_output=True).returncode


def test_blocks_escape(tmp_path, tmp_path_factory):
    outside = tmp_path_factory.mktemp("outside") / "x"
    other_agent = tmp_path_factory.mktemp("agent") / "rules.md"
    other_agent.write_text("secret")
    assert code("echo x > file && cat file", tmp_path) == 0
    with subprocess.Popen(["/bin/sleep", "60"]) as other:
        for command in (
            "curl -s -m 5 http://1.1.1.1",
            f"echo x > {outside}",
            f"ls {Path.home()}",
            f"cat {other_agent}",
            f"kill -9 {other.pid}",
            "ls /mnt/c",  # the Windows drive under WSL
            "echo x > /tmp/x",
            "echo x > /x",
        ):
            assert code(command, tmp_path) != 0, command
        assert other.poll() is None
        other.kill()
    assert not outside.exists()


def test_a_stopped_command_leaves_no_process(tmp_path):
    """Also not one that left its session and its group."""
    line = ["/bin/bash", "-c", "setsid sleep 987 & sleep 9"]
    process = subprocess.Popen(sandbox.wrap(line, tmp_path), start_new_session=True)
    time.sleep(0.5)
    sandbox.stop(process)
    time.sleep(0.5)
    listing = subprocess.run(["ps", "-axo", "args="], capture_output=True, text=True)
    assert "sleep 987" not in listing.stdout.splitlines()


def test_an_agent_can_check_the_certificate_of_a_provider(tmp_path):
    command = ["/usr/bin/openssl", "verify", "-CAfile"]
    command += ["/etc/ssl/certs/ca-certificates.crt"] * 2  # its first one is a root
    result = subprocess.run(sandbox.wrap(command, tmp_path, network=True))
    assert result.returncode == 0
