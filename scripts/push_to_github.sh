#!/usr/bin/env bash
# Create the GitHub repo and push. Run on YOUR machine (needs the GitHub CLI `gh`, logged in: `gh auth login`).
# Usage: bash scripts/push_to_github.sh quantummind private      # or: public
set -euo pipefail
NAME="${1:-quantummind}"; VIS="${2:-private}"
[ -d .git ] || { git init -b main && git add -A && git commit -m "Initial commit: QuantumMind cross-dataset quantum/classical benchmark"; }
gh repo create "$NAME" --"$VIS" --source=. --remote=origin --push
echo "Pushed: $(gh repo view --json url -q .url)"
