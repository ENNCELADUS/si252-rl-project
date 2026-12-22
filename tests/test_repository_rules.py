import re
import subprocess
import sys
from pathlib import Path
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[1]


def test_instruction_budget():
    rules = (ROOT / "AGENTS.md").read_text(encoding="utf-8")
    assert len(rules.splitlines()) < 50
    assert len(rules.split()) < 500
    assert (ROOT / "CLAUDE.md").read_text(encoding="utf-8").strip() == "@AGENTS.md"


def test_ruff_covers_source_and_tests():
    output = subprocess.check_output(
        [sys.executable, "-m", "ruff", "check", "--show-files", "."],
        cwd=ROOT,
        text=True,
    )
    found = set(map(Path, output.splitlines()))
    missing = [
        str(path.relative_to(ROOT))
        for folder in ("src", "tests")
        for path in (ROOT / folder).rglob("*")
        if path.suffix in {".py", ".pyi"} and path.is_file() and path not in found
    ]
    assert not missing, "Ruff skipped: " + ", ".join(missing)


def test_local_doc_links():
    pages = [ROOT / "README.md", ROOT / "AGENTS.md", *(ROOT / "docs").rglob("*.md")]
    missing = []
    for page in pages:
        text = page.read_text(encoding="utf-8")
        # shortcut: simple inline links only, use a Markdown parser for complex docs.
        for link in re.findall(r"\]\(([^)\s]+)", text):
            url = urlsplit(link)
            if url.scheme or url.netloc or not url.path or url.path.startswith("/"):
                continue
            if not (page.parent / unquote(url.path)).exists():
                missing.append(f"{page.relative_to(ROOT)} -> {link}")
    assert not missing, "\n".join(missing)


def test_readme_lists_every_document():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    links = {unquote(link) for link in re.findall(r"\]\(([^)\s#]+)", readme)}
    pages = [p.relative_to(ROOT).as_posix() for p in (ROOT / "docs").rglob("*.md")]
    unlisted = sorted(set(pages) - links)
    assert not unlisted, "Add to the README table: " + ", ".join(unlisted)
