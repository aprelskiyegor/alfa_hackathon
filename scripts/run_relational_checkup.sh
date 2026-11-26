#!/usr/bin/env bash
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$root"
umask 077
mkdir -p runs
run="$(mktemp -d "$root/runs/relational-XXXXXX")"
cluster="$(mktemp -d)"
pgbin="$(pg_config --bindir)"
trap '"$pgbin/pg_ctl" -D "$cluster/data" -m fast stop >/dev/null 2>&1 || true' EXIT
"$pgbin/initdb" -D "$cluster/data" -A trust --no-locale --encoding=UTF8 >/dev/null
"$pgbin/pg_ctl" -D "$cluster/data" -l "$run/postgres.log" -o "-k $cluster -c listen_addresses=''" -w start >/dev/null
unset PGSERVICE PGSERVICEFILE PGHOSTADDR PGOPTIONS
export PGHOST="$cluster" PGPORT=5432 PGUSER="$(id -un)" PGDATABASE=postgres
echo "Logs: $run"
.venv/bin/python scripts/relational_checkup.py "$run" "${1:-60}"
