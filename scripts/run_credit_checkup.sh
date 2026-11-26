#!/usr/bin/env bash
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
name="credit-default-ap"
mode="${1:-offline}"
if [[ $# -gt 1 ]]; then echo "Usage: bash scripts/run_credit_checkup.sh [offline|qwen]" >&2; exit 2; fi
case "$mode" in offline|qwen) ;; *) echo "Mode must be offline or qwen" >&2; exit 2;; esac
"$root/.venv/bin/python" "$root/scripts/load_checkup_dataset.py" "$name" "$mode"
case_dir="$root/runs/dataset-checkup/cases/$name"
run_dir="$case_dir/runs/$(date +%Y%m%d-%H%M%S)"
bash "$root/scripts/run_diagnostic.sh" "$case_dir/run/task.md" "$case_dir/.env.run" "$mode" "$run_dir"
