"""Conservative, row-preserving features from PostgreSQL relations."""
import pandas as pd


_TIME_TYPES = {"timestamp without time zone", "timestamp with time zone", "date"}
_MAX_AUX_ROWS = 250_000


def enrich(train, test, tables, read, *, excluded):
    shared = set(train.columns) & set(test.columns) - excluded
    # Prefer the original base schema. Newly joined fields never initiate a join.
    train_key_types = {name: dtype for name, dtype in tables[next(k for k in tables if k[1] == "train")].items()}
    test_key_types = tables[next(k for k in tables if k[1] == "test")]
    time_columns = [c for c in sorted(shared) if test_key_types.get(c) in _TIME_TYPES - {"date"}]
    report = []
    for relation, columns in tables.items():
        if relation[1] in {"train", "test", "sample_submission", "data_dictionary"}:
            continue
        keys = [c for c in sorted(shared & columns.keys()) if c.endswith("_id")
                and columns[c] in {"text", "character varying", "character", "bigint", "integer", "smallint"}
                and train_key_types.get(c) == test_key_types.get(c) == columns[c]]
        timestamps = [c for c, dtype in columns.items() if dtype in _TIME_TYPES]
        if len(keys) != 1:
            continue
        key = keys[0]
        if timestamps and (len(timestamps) != 1 or len(time_columns) != 1
                           or columns[timestamps[0]] == "date"):
            continue
        payload = [c for c, dtype in columns.items() if c not in excluded | {key, *timestamps}
                   and not c.endswith("_id") and dtype in {
                       "text", "character varying", "character", "boolean", "smallint",
                       "integer", "bigint", "real", "double precision", "numeric",
                   }]
        if not payload:
            continue
        keys_used = pd.concat([train[key], test[key]], ignore_index=True).dropna().unique().tolist()
        if not keys_used:
            continue
        window = None
        if timestamps:
            requests = pd.concat([train[[key, time_columns[0]]], test[[key, time_columns[0]]]],
                                 ignore_index=True).dropna()
            event = pd.to_datetime(requests[time_columns[0]], utc=True, errors="coerce")
            requests["_hour"] = (event - pd.Timedelta(nanoseconds=1)).dt.floor("h") - pd.Timedelta(hours=1)
            requests = requests[[key, "_hour"]].dropna().drop_duplicates()
            if requests.empty:
                continue
            hours = requests["_hour"]
            if columns[timestamps[0]] == "timestamp without time zone":
                hours = hours.dt.tz_localize(None)
            window = timestamps[0], requests[key].tolist(), [hour.to_pydatetime() for hour in hours]
        aux = read(relation, fields=[key, *timestamps, *payload], limit=_MAX_AUX_ROWS + 1,
                   key=key, values=keys_used, window=window)
        if aux is None:
            report.append({"relation": relation, "status": "read_failed"})
            continue
        source_keys = [key, *timestamps]
        if len(aux) > _MAX_AUX_ROWS:
            report.append({"relation": relation, "status": "row_limit"})
            continue
        if timestamps:
            clock = timestamps[0]
            aux[clock] = pd.to_datetime(aux[clock], utc=True, errors="coerce")
            valid = aux[clock].dropna()
            if valid.empty or not valid.eq(valid.dt.floor("h")).all():
                report.append({"relation": relation, "status": "not_hourly_aligned"})
                continue
        aux = aux.dropna(subset=source_keys)
        if aux.empty or aux.duplicated(source_keys).any():
            report.append({"relation": relation, "status": "empty_or_duplicate_keys"})
            continue

        lookup = aux.set_index(source_keys)[payload]
        names = [f"db_{relation[0]}_{relation[1]}_{c}" for c in payload]
        if len(set(names)) != len(names) or set(names) & (set(train.columns) | set(test.columns)):
            report.append({"relation": relation, "status": "name_collision"})
            continue
        coverage = []
        for frame in (train, test):
            if timestamps:
                event = pd.to_datetime(frame[time_columns[0]], utc=True, errors="coerce")
                # Bucket start. Its end must be strictly before the event.
                hour = (event - pd.Timedelta(nanoseconds=1)).dt.floor("h") - pd.Timedelta(hours=1)
                query = pd.MultiIndex.from_arrays([frame[key], hour])
            else:
                query = pd.Index(frame[key])
            coverage.append(round(float(query.isin(lookup.index).mean()), 4))
            values = lookup.reindex(query).set_axis(names, axis=1)
            values.index = frame.index
            frame[names] = values
        report.append({"relation": relation, "status": "joined", "keys": source_keys,
                       "coverage_train_test": coverage, "features": len(names)})
    return report
