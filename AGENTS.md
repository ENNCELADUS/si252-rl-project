# Project rules

Keep this file under 50 lines and 500 words. Keep one source for each rule.
Put mechanical rules in tools and tests. Keep history in Git or decision records.

## Project

- Before work, read the [research question](docs/research-question.md), the [roadmap](docs/roadmap.md)
  and the theory of your part: [software project](docs/swe/theory.md) or [olympiad](docs/oi/theory.md).
- Write docs in short, simple sentences (Simplified Technical English).
- Before you create a document, extend or replace an existing one. Delete text
  that is no longer true.
- Keep each fact in one document. Link to it from the others.
- Store detailed records in SQLite, not in Markdown: literature notes in
  `docs/literature-review.sqlite`, experiment runs in `results/results.sqlite`.
  Create a table with the first code that writes to it. Keep conclusions in `docs/`.
- Read papers with the Zotero MCP: `zotero_get_item_fulltext`, `zotero_read_pdf_pages`.
- Use `data/` only for inputs, such as benchmarks and public datasets.
- Track research status only with the check boxes in the
  [roadmap](docs/roadmap.md#work-items). Check an item only when its deliverable
  exists, in the same commit that adds the deliverable. Then add one line with
  the answer and a link to the deliverable.
- While an item is in progress or blocked, keep one `Now:` line under it.
  Replace that line with the answer when the item is done.
- Respect the API cost cap in the [roadmap](docs/roadmap.md#small-test-on-real-models).
  Never commit API keys.

## Work

- For a review or explanation, leave the checkout unchanged.
- Before edits, check Git status, affected callers, tests and configuration.
  Run the relevant tests to identify existing failures.
- Make the smallest change that solves the task. Preserve unrelated work.
- Validate external inputs. Fail clearly when required configuration is missing.
- Add a regression test for each fixed bug. Check observable behavior and failures.
- After each implementation wave, update all affected documentation, including
  the README. Replace stale text in place. Link to the source of truth.
- Run the checks in the README. Inspect skips and review the final diff.
  State what passed, what failed and what you could not verify.
- Let Codex (default model) review each new or changed mathematical model once: theory
  (real cases, papers) and code correctness. Fix each finding or say why not.

## Delivery

- Review the staged diff. Commit each verified, self-contained change using
  Conventional Commits. Exclude secrets, local artifacts and unrelated work.
- Push to the current branch's upstream by default unless the user requests
  local work only. Respect branch protections. Never force-push.
- Verify the remote commit. Distinguish a successful push from passing CI.
