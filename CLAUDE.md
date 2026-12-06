# CLAUDE.md

Project spec: `prd.md` (git-ignored, local only). Paper checks: `docs/paper_notes.md`.
Milestone reports: `docs/milestone_reports/M<n>.md`.
`prd.md` stays git-ignored. Before any M3 run, commit `docs/design.md` (hypotheses, method,
tests, paper-deviation table).

Commands: `uv sync`, `uv run pytest`, `uv run ruff check .`, `uv run lexdecomp <cmd> --smoke`.

## Working rules (copied from the PRD)

1. Work one milestone per session. Stop at the end, write the milestone report, and do not start the next milestone unprompted.
2. Never fabricate or estimate a result. Every number in the README, writeup, figures, and reports comes from a file in `results/`. If an experiment has not run, write "not run."
3. Do not tune anything to make a hypothesis come out true. Thresholds, k values, concepts, and sweeps are fixed by the PRD. Any change needs a line in the milestone report saying what changed and why.
4. Report failures plainly. A failed gate or a null result is recorded, not retried with new settings until it passes.
5. Write each test in T1 to T13 before the code it checks.
6. Treat the PRD's statements about the outside world as claims to verify: model IDs, dataset access, library behavior, and the paper recipe. Check the source and record the check in `docs/paper_notes.md`.
7. When the PRD is ambiguous or wrong, stop and ask instead of choosing silently.
8. Keep the core readable. `pursuit.py` stays under 150 lines, uses NumPy only, and has a docstring per function that states the math.
9. Do not write interpretive prose in writeup sections 3 to 5. Leave marked placeholders.
10. Add no dependency without listing it in the milestone report.
11. Commit after each passing test group, with a message that names the milestone.
