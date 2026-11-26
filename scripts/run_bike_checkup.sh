#!/usr/bin/env bash
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
name="bike-temporal-regression"
mode="${1:-offline}"
if [[ $# -gt 1 ]]; then echo "Usage: bash scripts/run_bike_checkup.sh [offline|qwen|ollama]" >&2; exit 2; fi
case "$mode" in offline|qwen|ollama) ;; *) echo "Mode must be offline, qwen or ollama" >&2; exit 2;; esac
load_mode="$mode"
if [[ "$mode" == ollama ]]; then load_mode=offline; fi
"$root/.venv/bin/python" "$root/scripts/load_checkup_dataset.py" "$name" "$load_mode"
case_dir="$root/runs/dataset-checkup/cases/$name"
run_dir="$case_dir/runs/$(date +%Y%m%d-%H%M%S)"
bash "$root/scripts/run_diagnostic.sh" "$case_dir/run/task.md" "$case_dir/.env.run" "$mode" "$run_dir"
