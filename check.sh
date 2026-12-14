#!/usr/bin/env bash
# Single quality gate used by CI and by build-lab before every push:
# format check, lint, tests.
set -euo pipefail
cd "$(dirname "$0")"
python3 -m ruff format --check .
python3 -m ruff check .
python3 -m pytest -q
