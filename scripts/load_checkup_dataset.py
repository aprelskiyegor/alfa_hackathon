"""Create/load an isolated PostgreSQL database for one prepared diagnostic dataset."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import psycopg
from dotenv import dotenv_values
from psycopg import sql

ROOT = Path(__file__).resolve().parents[1]
SUITE = ROOT / "runs" / "dataset-checkup"
BASE_ENV = ROOT / "runs" / "iris-postgres-checkup" / ".env.iris"
NAME_TO_DB = {
    "bike-temporal-regression": "diag_bike",
    "credit-default-ap": "diag_credit",
    "adult-missing-categories": "diag_adult",
}


def main() -> int:
    name = sys.argv[1] if len(sys.argv) >= 2 else ""
    mode = sys.argv[2] if len(sys.argv) == 3 else "offline"
    if name not in NAME_TO_DB:
        raise SystemExit(f"Expected one of: {', '.join(NAME_TO_DB)}")
    if mode not in {"offline", "qwen"}:
        raise SystemExit("Mode must be offline or qwen")
    case = SUITE / "cases" / name
    source = case / "source"
    pg = {k: v for k, v in dotenv_values(BASE_ENV).items() if v is not None}
    admin = {
        "host": pg["PGHOST"], "port": int(pg["PGPORT"]), "user": pg["PGUSER"],
        "password": pg["PGPASSWORD"], "dbname": "postgres", "connect_timeout": 10,
    }
    dbname = NAME_TO_DB[name]

    with psycopg.connect(**admin, autocommit=True) as conn:
        if not conn.execute("SELECT 1 FROM pg_database WHERE datname = %s", (dbname,)).fetchone():
            conn.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(dbname)))

    frames = {table: pd.read_csv(source / f"{table}.csv")
              for table in ("train", "test", "sample_submission")}
    env = dict(pg)
    if mode == "qwen":
        llm = {k: v for k, v in dotenv_values(ROOT / ".env").items() if v is not None}
        if not llm.get("OPENAI_API_KEY"):
            raise SystemExit("Qwen mode requires OPENAI_API_KEY in the project .env")
        env.update({key: llm[key] for key in (
            "OPENAI_BASE_URL", "OPENAI_API_KEY", "OPENAI_MODEL", "AGENT_MAX_COST",
            "AGENT_MAX_TOKENS", "AGENT_EXTRA_BODY",
        ) if key in llm})
    env["PGDATABASE"] = dbname
    env_path = case / ".env.run"
    env_path.write_text("".join(f"{key}={value}\n" for key, value in env.items()))
    env_path.chmod(0o600)
    with psycopg.connect(
        host=pg["PGHOST"], port=int(pg["PGPORT"]), user=pg["PGUSER"],
        password=pg["PGPASSWORD"], dbname=dbname, connect_timeout=10,
    ) as conn:
        tables = {row[0] for row in conn.execute(
            "SELECT tablename FROM pg_tables WHERE schemaname = 'public'"
        )}
        expected = {"train", "test", "sample_submission"}
        if tables - expected:
            raise RuntimeError(f"{dbname} already contains unrelated public tables: {sorted(tables)}")
        if tables and not expected.issubset(tables):
            raise RuntimeError(f"{dbname} has an incomplete prior setup: {sorted(tables & expected)}")
        if expected.issubset(tables):
            existing_counts = conn.execute(
                "SELECT (SELECT count(*) FROM train), (SELECT count(*) FROM test), "
                "(SELECT count(*) FROM sample_submission)"
            ).fetchone()
            desired_counts = tuple(len(frames[key]) for key in ("train", "test", "sample_submission"))
            if existing_counts != desired_counts:
                raise RuntimeError(
                    f"{dbname} already contains dataset tables with row counts {existing_counts}, "
                    f"expected {desired_counts}; left untouched"
                )
            print(f"{dbname} already has the expected tables and row counts {existing_counts}")
        else:
            train_types = {}
            for column in frames["train"].columns:
                dtype = frames["train"][column].dtype
                train_types[column] = ("BIGINT" if pd.api.types.is_integer_dtype(dtype) else
                                       "DOUBLE PRECISION" if pd.api.types.is_float_dtype(dtype) else "TEXT")
            for table, frame in frames.items():
                definitions = []
                for column in frame.columns:
                    if table == "sample_submission" and column != "id":
                        type_name = train_types[column]
                    else:
                        dtype = frame[column].dtype
                        type_name = ("BIGINT" if pd.api.types.is_integer_dtype(dtype) else
                                     "DOUBLE PRECISION" if pd.api.types.is_float_dtype(dtype) else "TEXT")
                    definitions.append(sql.SQL("{} {}").format(sql.Identifier(column), sql.SQL(type_name)))
                conn.execute(sql.SQL("CREATE TABLE {} ({})").format(
                    sql.Identifier(table), sql.SQL(", ").join(definitions)))
        if not expected.issubset(tables):
            for table in ("train", "test", "sample_submission"):
                with (source / f"{table}.csv").open("rb") as file, conn.cursor().copy(
                    sql.SQL("COPY {} FROM STDIN WITH (FORMAT CSV, HEADER TRUE)").format(sql.Identifier(table))
                ) as copy:
                    while chunk := file.read(1024 * 1024):
                        copy.write(chunk)
        counts = conn.execute(
            "SELECT (SELECT count(*) FROM train), (SELECT count(*) FROM test), "
            "(SELECT count(*) FROM sample_submission)"
        ).fetchone()
    print(f"Loaded {name} into {dbname}: train/test/template={counts}")
    print(env_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
