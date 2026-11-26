#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 1 || $# -gt 4 ]]; then
    echo "Usage: bash scripts/run_diagnostic.sh TASK.md [ENV_FILE] [qwen|offline|ollama] [RUN_DIR]" >&2
    exit 2
fi

task="$(realpath -e -- "$1")"
mode="${3:-qwen}"
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
args=()
if [[ -n "${2:-}" ]]; then
    args+=(--env-file "$(realpath -e -- "$2")")
fi
case "$mode" in
    offline) args+=(--offline) ;;
    ollama)
        export AUTOML_PROVIDER=ollama
        export OPENAI_BASE_URL="${OLLAMA_CHECKUP_URL:-http://127.0.0.1:11434}"
        export OPENAI_MODEL="${OLLAMA_MODEL:-qwen3.5:9b}"
        export OPENAI_API_KEY=
        export OLLAMA_NUM_CTX="${OLLAMA_NUM_CTX:-8192}"
        export AGENT_PROMPT_CHARS="${AGENT_PROMPT_CHARS:-16000}"
        args+=(--n-jobs "${DIAGNOSTIC_N_JOBS:-2}")
        if ! curl -fsS --max-time 5 "$OPENAI_BASE_URL/api/tags" |
            "$root/.venv/bin/python" -c 'import json, sys; sys.exit(not any(model["name"] == sys.argv[1] for model in json.load(sys.stdin)["models"]))' "$OPENAI_MODEL"; then
            printf 'Start Ollama and install the model: ollama pull %s\n' "$OPENAI_MODEL" >&2
            exit 2
        fi
        ;;
    qwen)
        if [[ -z "${2:-}" && -z "${OPENAI_API_KEY:-}" ]]; then
            echo "Provide an env file or configure the LLM in the shell." >&2
            exit 2
        fi
        ;;
    *) echo "Unknown mode: $mode" >&2; exit 2 ;;
esac

umask 077
if [[ -n "${4:-}" ]]; then
    run="$(realpath -m -- "$4")"
    mkdir -p "$run"
else
    mkdir -p "$root/runs"
    run="$(mktemp -d "$root/runs/diagnostic-$(date +%Y%m%d-%H%M%S)-XXXXXX")"
fi
printf 'Logs: %s\n' "$run"
printf 'mode=%s\nbudget_seconds=7200\ntask=%s\n' "$mode" "$task" > "$run/invocation.txt"
entrypoint="$(realpath -e -- "${DIAGNOSTIC_SOLUTION:-$root/solution.py}")"
printf 'solution=%s\n' "$entrypoint" >> "$run/invocation.txt"

exit_code=0
"$root/.venv/bin/python" -u "$entrypoint" "$task" "${args[@]}" \
    --time-budget 7200 --run-dir "$run" 2>&1 | tee "$run/console.log" || exit_code=$?
printf '%s\n' "$exit_code" > "$run/exit_code.txt"
if [[ -f "$run/report.json" ]]; then
    cp -- "$(dirname -- "$task")/submission.csv" "$run/submission.csv"
    case_dir="$(dirname -- "$(dirname -- "$task")")"
    labels="$case_dir/evaluation/holdout_labels.csv"
    if [[ -f "$labels" ]]; then
        "$root/.venv/bin/python" "$root/scripts/evaluate_checkup.py" "$run" "$case_dir" \
            >"$run/evaluation.log" 2>&1
    fi
fi
exit "$exit_code"
