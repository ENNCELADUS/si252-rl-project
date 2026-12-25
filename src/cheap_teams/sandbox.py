"""Runs commands of a model without network, and with writes only in one folder.

It needs Linux and bubblewrap (`bwrap`). A command sees only the system programs in /usr
and its folder: no user files, no folder of another agent, no process outside, and no
drives or programs of Windows under WSL.
"""

import os
import signal
import subprocess
import tempfile
import time
from pathlib import Path

OUTPUT = 4000
STACK_KB = 262_144  # contest servers give the stack more than the usual 8 MB


def wrap(command: list[str], folder=None, network=False, readable=()) -> list[str]:
    """The command in a sandbox. It can write in `folder`, and read `readable` too."""
    line = ["/usr/bin/bwrap", "--unshare-all", "--die-with-parent"]
    line += ["--ro-bind", "/usr", "/usr", "--proc", "/proc", "--dev", "/dev"]
    for name in ("bin", "sbin", "lib", "lib64"):
        line += ["--symlink", f"usr/{name}", f"/{name}"]
    paths = ["/etc/alternatives", "/etc/ld.so.cache", *readable]
    if network:
        line.append("--share-net")
        paths += ["/etc/resolv.conf", "/etc/hosts", "/etc/nsswitch.conf"]
        paths.append("/etc/ssl/certs")  # to check the certificate of a provider
    for path in paths:
        line += ["--ro-bind", str(path), str(path)]
    if folder:
        folder = str(Path(folder).resolve())
        line += ["--bind", folder, folder]
    return [*line, "--remount-ro", "/", "--", *command]


def timed(program: str) -> list[str]:
    """A program that can only read its folder. The last line of its error output has
    what `used` returns, from the kernel."""
    command = ["/usr/bin/time", "-q", "-f", "\n%U %S %M", program]
    return wrap(command, readable=[Path(program).resolve().parent])


def used(errors: Path) -> tuple[float, float]:
    """CPU seconds and the largest memory in MB, or infinity if the run was stopped."""
    with errors.open("rb") as file:
        file.seek(max(0, errors.stat().st_size - 100))
        last = file.read().splitlines()[-1:]
    try:
        user, system, kilobytes = map(float, last[0].split())
    except (IndexError, ValueError):
        return float("inf"), float("inf")
    return user + system, kilobytes / 1024


def run(command: str, folder: Path, seconds: float = 30, memory_mb: int = 1024) -> str:
    """Run a shell command. Returns the exit state and the shortened output."""
    # The limit for each file stops endless output before it fills the disk.
    limits = f"ulimit -f 200000; ulimit -s {STACK_KB}"
    line = ["/bin/bash", "-c", f"{limits}\n{command}"]
    env = {"PATH": "/usr/bin:/bin", "HOME": str(folder), "TMPDIR": str(folder)}
    with tempfile.TemporaryFile() as output:
        process = subprocess.Popen(
            wrap(line, folder),
            cwd=folder,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=output,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        end, state = time.monotonic() + seconds, None
        try:
            while state is None:
                try:
                    state = f"exit code {process.wait(0.1)}"
                except subprocess.TimeoutExpired:
                    if time.monotonic() > end:
                        state = f"stopped after {seconds:g} seconds"
                    elif _memory_mb(process.pid) > memory_mb:
                        state = f"stopped: more than {memory_mb} MB of memory"
        finally:
            stop(process)
        size = output.seek(0, os.SEEK_END)
        output.seek(0)
        text = output.read(OUTPUT // 2 if size > OUTPUT else OUTPUT)
        if size > OUTPUT:
            output.seek(size - OUTPUT // 2)
            text += b"\n[... cut ...]\n" + output.read(OUTPUT // 2)
    return f"[{state}]\n{text.decode(errors='replace')}"


def stop(process: subprocess.Popen) -> None:
    """Stop a process that has its own session, with all its children."""
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    process.wait()


def _memory_mb(sandbox: int) -> float:
    """The memory of all processes in a sandbox, without the compiler: g++ needs 300 MB
    for bits/stdc++.h, and some problems allow only 256 MB."""
    command = ["/usr/bin/ps", "-axo", "ppid=,pidns=,rss=,comm="]
    listing = subprocess.run(command, capture_output=True, text=True).stdout
    rows = [line.split(None, 3) for line in listing.splitlines()]
    spaces = {space for parent, space, *_ in rows if int(parent) == sandbox}
    sizes = (int(r) for _, s, r, name in rows if s in spaces and name != "cc1plus")
    return sum(sizes) / 1024
