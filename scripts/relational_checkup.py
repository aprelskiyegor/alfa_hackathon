"""Compare identical PostgreSQL tasks with and without auxiliary tables."""
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import psycopg

from psycopg import sql

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
from agent_db import read_task_tables
from agent_features import apply_ops


def load(frame, table, columns):
    with psycopg.connect() as conn:
        conn.execute(sql.SQL("CREATE TABLE {} ({})").format(sql.Identifier(table), sql.SQL(columns)))
        with conn.cursor().copy(sql.SQL("COPY {} FROM STDIN CSV HEADER").format(sql.Identifier(table))) as copy:
            copy.write(frame.to_csv(index=False).encode())


def main():
    output, budget = Path(sys.argv[1]), sys.argv[2]
    rng = np.random.default_rng(42)
    devices = np.arange(48)
    offsets = rng.normal(0, 8, len(devices))
    hours = pd.date_range("2025-01-01", periods=96, freq="h", tz="UTC")
    frame = pd.MultiIndex.from_product([hours, devices], names=["observed_at", "device_id"]).to_frame(index=False)
    frame.insert(0, "id", np.arange(len(frame)))
    frame["observed_at"] += pd.Timedelta(minutes=30)
    frame["load"] = rng.normal(size=len(frame))
    signal = rng.normal(size=len(frame))
    frame["demand"] = 30 + offsets[frame.device_id] + 7 * signal + 2 * frame.load + rng.normal(size=len(frame))
    train, holdout = frame.iloc[: 72 * len(devices)], frame.iloc[72 * len(devices):]
    test = holdout.drop(columns="demand")
    columns = "id bigint, observed_at timestamptz, device_id bigint, load float8"
    load(train, "train", columns + ", demand float8")
    load(test, "test", columns)
    load(test[["id"]].assign(demand=0), "sample_submission", "id bigint, demand float8")
    labels = holdout.set_index("id").demand

    results = {}
    for enriched in (False, True):
        name = "with_relations" if enriched else "base"
        if enriched:
            lookup = pd.DataFrame({"device_id": devices, "capacity_index": offsets,
                                   "device_group": np.where(devices % 2 == 0, "even", "odd")})
            lookup = pd.concat([lookup, lookup.iloc[[0]], lookup.iloc[[0]].assign(capacity_index=1e6, device_group="conflict")])
            load(lookup, "devices", "device_id bigint, capacity_index float8, device_group text")
            historical = frame[["device_id"]].copy()
            historical["bucket"] = frame.observed_at.dt.floor("h") - pd.Timedelta(hours=1)
            historical["sensor_index"] = signal
            # Remove the exact match for one event and duplicate another source key.
            gap, duplicate = 73 * len(devices), 74 * len(devices)
            gaps = [gap, *[h * len(devices) + 1 for h in range(12, 72, 3)]]
            history = pd.concat([historical.drop(index=gaps), historical.iloc[[duplicate]]])
            future = historical.tail(len(devices)).assign(
                bucket=hours[-1] + pd.Timedelta(hours=1), sensor_index=1e9)
            load(pd.concat([history, future]), "sensor_history",
                 "device_id bigint, bucket timestamptz, sensor_index float8")
        if enriched:
            with psycopg.connect() as conn:
                conn.execute("CREATE TABLE device_limits (source_device bigint, source_group integer, rating float8, PRIMARY KEY (source_device, source_group))")
                conn.execute("INSERT INTO device_limits SELECT generate_series(0, 47), 1, 2")
                for relation in ("train", "test"):
                    conn.execute(sql.SQL("ALTER TABLE {} ADD COLUMN event_group integer DEFAULT 1").format(sql.Identifier(relation)))
                    conn.execute(sql.SQL("ALTER TABLE {} ADD FOREIGN KEY (device_id, event_group) REFERENCES device_limits (source_device, source_group)").format(sql.Identifier(relation)))
        tr, te, _, _, joins = read_task_tables(database_template=True)
        assert sorted(tr.id) == sorted(train.id) and sorted(te.id) == sorted(test.id)
        if enriched:
            assert len(joins) == 3 and all(x["status"] == "joined" for x in joins), joins
            assert all(x["coverage_train_test"] == [1.0, 1.0] for x in joins), joins
            assert sum(j["duplicate_source_rows"] for j in joins) == 5
            fk = next(j for j in joins if j["relation"][1] == "device_limits")
            assert fk["key_source"] == "foreign_key"
            assert fk["key_mapping"] == [("device_id", "source_device"), ("event_group", "source_group")]
            assert all(part.db_public_device_limits_rating.eq(2).all() for part in (tr, te))
            history_join = next(x for x in joins if x["relation"][1] == "sensor_history")
            assert history_join["older_matches_train_test"] == [20, 1]
            assert history_join["age_hours_train_test"] == [
                {"median": .5, "p95": .5, "max": 1.5}, {"median": .5, "p95": .5, "max": 1.5}]
            devices_join = next(x for x in joins if x["relation"][1] == "devices")
            assert devices_join["categorical_conflict_share_by_column"] == {"device_group": 0.0208}
            assert all(part.loc[part.device_id == 0, "db_public_devices_device_group"].isna().all()
                       for part in (tr, te))
            expected = pd.Series(signal, index=frame.id)
            expected.loc[gaps] = expected.loc[np.array(gaps) - len(devices)].to_numpy()
            age_column = history_join["age_column"]
            sensor_column = "db_public_sensor_history_sensor_index"
            masked, _ = apply_ops(te, [], [{"op": "mask_stale", "age_col": age_column,
                                            "cols": [sensor_column], "max_hours": 1}])
            assert masked.loc[te.id == gap, sensor_column].isna().all()
            np.testing.assert_allclose(masked.loc[te.id != gap, sensor_column],
                                       te.loc[te.id != gap, sensor_column])
            for part in (tr, te):
                np.testing.assert_allclose(part.db_public_devices_capacity_index, part.device_id.map(dict(enumerate(offsets))))
            for part in (tr, te):
                np.testing.assert_allclose(part.db_public_sensor_history_sensor_index, part.id.map(expected))
        case = output / name
        case.mkdir()
        task = case / "task.md"
        task.write_text("# Device demand\nPredict demand from features available at observation time. "
                        "Primary metric: RMSE. Output one prediction per id.\n")
        with (case / "console.log").open("w") as log:
            subprocess.run([sys.executable, str(root / "solution.py"), str(task), "--offline",
                            "--time-budget", budget, "--n-jobs", "2", "--run-dir", str(case)],
                           stdout=log, stderr=subprocess.STDOUT, check=True)
        pred = pd.read_csv(case / "submission.csv").set_index("id").demand
        assert pred.index.is_unique and set(pred.index) == set(labels.index)
        results[name] = {"rmse": float(np.sqrt(np.mean((pred - labels) ** 2))), "joins": joins}
        (output / "metrics.json").write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
