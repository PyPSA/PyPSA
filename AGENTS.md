<!--
SPDX-FileCopyrightText: PyPSA Contributors

SPDX-License-Identifier: MIT
-->

# Workbench rules

Rules for the bot on the Forgejo workbench of PyPSA. Upstream carries no agent instruction files, so these are the only ones. This file is part of the overlay path set, which the upstream sync keeps on Forgejo and never sends upstream. (a3821aef)

## Running tests on the devbox

- The sandbox blocks `data.pypsa.org` and multiprocessing semaphores. Tests and doctests that download example networks, `test_lopf_mga.py::test_multiple_directions` and the MGA doctest fail here for that reason alone. Set `JOBLIB_MULTIPROCESSING=0` so joblib-based tests (tsam segmentation) don't error on the semaphore warning. (a3821aef)
- A fresh worktree has no `.venv`, so `uv run --no-sync` fails there until `uv sync --extra dev` has run once. (a3821aef)
- `test/test_docs.py --test-docs` skips every doctest when Cartopy is missing. The lock has no Cartopy, but PyPI is reachable, so `uv run --no-sync --with cartopy pytest test/test_docs.py --test-docs -k <module>` runs the real docs job (drop `--offline` for packages not in the uv cache). The go_links, MGA, examples and charts.md doctests fail here for sandbox reasons only. `pytest --doctest-modules pypsa/...` fails at collection on a numpy binary-compatibility warning. (7cde46f6)
- `jupyter nbconvert --execute` fails here because the sandbox blocks the kernel's socket bind. Execute a notebook as a script instead: `uv run --no-sync jupyter nbconvert --to script <nb> --output-dir /tmp/nb`, then run it with `MPLBACKEND=Agg .venv/bin/python -W error::DeprecationWarning`, prepending `from IPython.display import display` when a cell calls `display`. (782f54c5)
- `pre-commit` dies on the same semaphore block; run `uv run --no-sync ruff check` and `ruff format` on touched files instead. The `PLR0917` hits it reports are pre-existing. (a3821aef)
- Master CI installs with `--upgrade`, so it can break on releases newer than the lock. Reproduce that env by layering the new versions: `uv run --no-sync --offline --with "pandas==<new>" --with "linopy==<new>" pytest ...`, using versions in the uv cache. macOS has no `timeout`, so keep each pytest call to a file group that finishes in under 10 minutes instead. (107b2117)
