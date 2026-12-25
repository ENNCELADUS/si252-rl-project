"""Score C++ programs on LiveOIBench problems with the official evaluator.

`prepare` downloads one fixed commit of the evaluator, and changes the few lines that
are not safe or not right with our sandbox.
"""

import io
import sys
import tarfile
import tempfile
import urllib.request
from pathlib import Path

DATA = Path(__file__).resolve().parents[2] / "data" / "liveoibench"
EVALUATOR = DATA / "evaluator"
PROBLEMS = DATA / "problems"

COMMIT = "7759e3b8672307cfbdc8ab8e679bd87cc1dd4c12"
URL = f"https://codeload.github.com/LiveOIBench/LiveOIBench-Evaluation/tar.gz/{COMMIT}"

IMPORT = "import psutil\nfrom cheap_teams.sandbox import STACK_KB, timed, used, wrap\n"
# File, old text, new text, and how often the old text must occur.
PATCHES = [
    # A program can also attack the compiler.
    ("base_judge.py", "import math\n", IMPORT, 1),
    (
        "base_judge.py",
        "                compile_command,\n",
        "                wrap(compile_command, Path(self.evaluation_path)),\n"
        "                timeout=60,\n"
        "                env={\n"
        '                    "PATH": "/usr/bin:/bin",\n'
        '                    "TMPDIR": os.path.dirname(executable_path),\n'
        "                },\n",
        2,
    ),
    ("base_judge.py", "subprocess.CalledProcessError", "subprocess.SubprocessError", 2),
    # A test that one subtask skipped must still run for the next subtask.
    ("base_judge.py", "                already_run.add(remaining_case)\n", "", 1),
    ("base_judge.py", "results_dict[remaining_case] = skipped_result", "", 1),
    # Run without network, keys and writes outside the folder of the program.
    ("batch_judge.py", "import psutil\n", IMPORT, 1),
    (
        "batch_judge.py",
        "return [executable_path]",
        "return timed(executable_path)",
        1,
    ),
    # Output goes to a file of limited size, so an endless loop cannot fill the memory.
    (
        "batch_judge.py",
        "            stdout=subprocess.PIPE,\n"
        "            stderr=subprocess.PIPE,\n"
        "            preexec_fn",
        '            stdout=open(output_file, "wb"),\n'
        '            stderr=open(output_file + ".err", "wb"),\n'
        "            env={},\n"
        "            preexec_fn",
        1,
    ),
    (
        "batch_judge.py",
        "        monitor_thread.join()\n",
        "        monitor_thread.join()\n"
        "        stdout_data = Path(output_file).read_bytes()\n"
        '        cpu, memory = used(Path(output_file + ".err"))\n'
        '        monitor_data["max_cpu_time"] = cpu\n'
        '        monitor_data["max_memory"] = memory\n',
        1,
    ),
    (
        "batch_judge.py",
        "stdout_data.decode()",
        'stdout_data.decode(errors="replace")',
        1,
    ),
    (
        "batch_judge.py",
        "    resource.setrlimit(resource.RLIMIT_AS,",
        "    resource.setrlimit(resource.RLIMIT_FSIZE, (1 << 28, 1 << 28))\n"
        "    resource.setrlimit(resource.RLIMIT_STACK, (STACK_KB << 10,) * 2)\n"
        "    resource.setrlimit(resource.RLIMIT_AS,",
        1,
    ),
    # The program is a child of the sandbox. The monitor only stops slow programs, and
    # the times of the kernel decide.
    (
        "batch_judge.py",
        "            cpu_time = proc.cpu_times().user + proc.cpu_times().system\n",
        "            family = [proc, *proc.children(recursive=True)]\n"
        "            cpu_time = sum(sum(p.cpu_times()[:2]) for p in family)\n",
        1,
    ),
    (
        "batch_judge.py",
        "        except psutil.NoSuchProcess:\n            break\n",
        "        except psutil.NoSuchProcess:\n            pass  # one of them ended\n",
        1,
    ),
    (
        "batch_judge.py",
        "if result['exit_code'] == 0:",
        "if result['exit_code'] == 0 and cpu_time <= cpu_time_limit:",
        1,
    ),
]


def prepare() -> None:
    """Download and change the evaluator, if it is not there yet."""
    if EVALUATOR.exists():
        return
    DATA.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(URL, timeout=60) as response:
        archive = tarfile.open(fileobj=io.BytesIO(response.read()))
    with tempfile.TemporaryDirectory(dir=DATA) as folder:
        archive.extractall(folder, filter="data")
        (root,) = Path(folder).iterdir()
        for name, old, new, count in PATCHES:
            file = root / "src" / "judges" / name
            text = file.read_text()
            if text.count(old) != count:
                raise RuntimeError(f"The evaluator changed: {old!r} in {name}")
            file.write_text(text.replace(old, new))
        root.rename(EVALUATOR)


def score(problem_id: str, cpp_source: str) -> float:
    """Official points of a program, from 0 to 100."""
    folder = PROBLEMS / problem_id
    if not (folder / "problem.json").exists():
        raise FileNotFoundError(f"No tests of {problem_id}: run select_problems.py")
    prepare()
    if str(EVALUATOR / "src") not in sys.path:
        sys.path.append(str(EVALUATOR / "src"))
    from judges import BatchJudge, Problem

    # The evaluator puts the names in shell commands, so give it plain ones.
    problem = Problem(str(folder), "task", "0", "contest", "round", "")
    with tempfile.TemporaryDirectory() as work:
        source = Path(work, "solution.cpp")
        source.write_text(cpp_source)
        best = 0.0
        for _ in range(2):  # a busy computer can make a program too slow, so try again
            result, _ = BatchJudge(work).judge(
                problem, str(source), stop_on_failure=True
            )
            best = max(best, 100 * result["score"] / problem.get_total_points())
            if best == 100:
                break
    return best
