"""Runs commands of a model without network, and with writes only in one folder."""

import os
import signal
import subprocess
import tempfile
import time
from pathlib import Path

# Model code must not read the user's files, the folder of another agent, or the keys
# of another process.
PROFILE = """(version 1)
(allow default)
{network}
(deny file-write*)
(allow file-write* (subpath "{folder}") (literal "/dev/null"))
(deny file-read* (subpath "{home}"))
(deny file-read* (subpath "/private/var/folders") (subpath "/private/tmp"))
(allow file-read-metadata (subpath "/private/var/folders") (subpath "/private/tmp"))
(allow file-read* (subpath "{folder}"))
(deny process-info*)
(allow process-info* (target self))
(deny signal)
(allow signal (target same-sandbox))
(deny process-exec (literal "/bin/ps"))
"""
TOOLS = "/Library/Developer/CommandLineTools"
OUTPUT = 4000
HEADERS = (
    "algorithm any array atomic bitset cassert cctype cerrno cfloat charconv chrono "
    "cinttypes climits cmath complex condition_variable cstdarg cstddef cstdint "
    "cstdio cstdlib cstring ctime deque exception forward_list fstream functional "
    "future initializer_list iomanip iostream iterator limits list locale map "
    "memory mutex new numeric optional queue random ratio regex set shared_mutex "
    "sstream stack stdexcept string string_view system_error thread tuple "
    "type_traits typeindex typeinfo unordered_map unordered_set utility valarray "
    "variant vector"
)

# On macOS, std::cin needs 1.4 microseconds for a number, and with this buffer 0.2.
# Without it, correct programs with a large input are too slow. scanf still works.
FAST_CIN = """#include <cstdio>
#include <iostream>
static struct FastCin : std::streambuf {
    FastCin() { std::cin.rdbuf(this); }
    int underflow() {
        return stdin->_r > 0 ? *stdin->_p : ungetc(getc_unlocked(stdin), stdin);
    }
    int uflow() { return getc_unlocked(stdin); }
    int pbackfail(int c) { return ungetc(c, stdin); }
} &fast_cin = *new FastCin;
"""
# Contest servers give the stack more than the 8 MB of macOS.
COMPILER = f"""#!/bin/sh
exec {TOOLS}/usr/bin/clang++ -include "${{0%/*}}/../.include/fast_cin.h" \\
  -Wno-unused-command-line-argument -Wl,-stack_size,0x10000000 "$@"
"""


def wrap(command: list[str], folder: Path, network: bool = False) -> list[str]:
    """The command in a sandbox. `folder` must be outside the home folder."""
    profile = PROFILE.format(
        network="" if network else "(deny network*)",
        folder=Path(folder).resolve(),
        home=Path.home().resolve(),
    )
    return ["/usr/bin/sandbox-exec", "-p", profile, *command]


def prepare(folder: Path) -> None:
    """Adds bits/stdc++.h, and a g++ with fast input and a large stack."""
    header = folder / ".include/bits/stdc++.h"
    header.parent.mkdir(parents=True)
    header.write_text("".join(f"#include <{name}>\n" for name in HEADERS.split()))
    (folder / ".include/fast_cin.h").write_text(FAST_CIN)
    (folder / ".bin").mkdir()
    (folder / ".bin/g++").write_text(COMPILER)
    (folder / ".bin/g++").chmod(0o755)


def run(command: str, folder: Path, seconds: float = 30, memory_mb: int = 1024) -> str:
    """Run a shell command. Returns the exit state and the shortened output."""
    # The limit on written files stops endless output before it fills the disk.
    line = ["/bin/bash", "-c", f"ulimit -f 400000\n{command}"]
    env = {
        "PATH": f"{folder}/.bin:{TOOLS}/usr/bin:/usr/bin:/bin:/usr/sbin:/sbin",
        "SDKROOT": f"{TOOLS}/SDKs/MacOSX.sdk",
        "HOME": str(folder),
        "TMPDIR": str(folder),
        "CPLUS_INCLUDE_PATH": str(folder / ".include"),
    }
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
    except (ProcessLookupError, PermissionError):
        pass  # macOS gives a permission error if only finished processes are left
    process.wait()


def _memory_mb(group: int) -> float:
    command = ["/bin/ps", "-axo", "pgid=,rss="]
    listing = subprocess.run(command, capture_output=True, text=True).stdout
    rows = (line.split() for line in listing.splitlines())
    return sum(int(rss) for pgid, rss in rows if int(pgid) == group) / 1024
