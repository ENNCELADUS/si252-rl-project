"""Runs the agent program without access to the rest of the computer.

It needs Linux and bubblewrap (`bwrap`). A command sees only the system programs in /usr
and its folder: no user files, no folder of another agent, no process outside, and no
drives or programs of Windows under WSL.
"""

import os
import signal
import subprocess
from pathlib import Path


def wrap(command: list[str], folder, network=False, readable=()) -> list[str]:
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
    folder = str(Path(folder).resolve())
    line += ["--bind", folder, folder]
    return [*line, "--remount-ro", "/", "--", *command]


def stop(process: subprocess.Popen) -> None:
    """Stop a process that has its own session, with all its children."""
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    process.wait()
