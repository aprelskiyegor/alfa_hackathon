"""Conservative, row-preserving features from PostgreSQL relations."""
import pandas as pd


_TIME_TYPES = {"timestamp without time zone", "timestamp with time zone", "date"}
_MAX_AUX_ROWS = 250_000
_HISTORY_OFFSETS = range(4)


def enrich(train, test, tables, read, *, excluded, foreign_keys=None):
    shared = set(train.columns) & set(test.columns) - excluded
    # Prefer the original base schema. Newly joined fields never initiate a join.
    train_key_types = {name: dtype for name, dtype in tables[next(k for k in tables if k[1] == "train")].items()}
    test_key_types = tables[next(k for k in tables if k[1] == "test")]
    time_columns = [c for c in sorted(shared) if test_key_types.get(c) in _TIME_TYPES - {"date"}]
    report = []
    foreign_keys = foreign_keys or {}
    train_only = set(train.columns) - set(test.columns)
    for relation, columns in tables.items():
        if relation[1] in {"train", "test", "sample_submission", "data_dictionary"}:
            continue
        if train_only & columns.keys():
            report.append({"relation": relation, "status": "contains_train_only_columns"})
            continue
        keys = [c for c in sorted(shared & columns.keys()) if c.endswith("_id")
                and columns[c] in {"text", "character varying", "character", "bigint", "integer", "smallint"}
                and train_key_types.get(c) == test_key_types.get(c) == columns[c]]
        timestamps = [c for c, dtype in columns.items() if dtype in _TIME_TYPES]
        declared = foreign_keys.get(relation, set()) if not timestamps else set()
        if len(declared) > 1:
            report.append({"relation": relation, "status": "ambiguous_foreign_keys"})
            continue
        mapping = next(iter(declared)) if declared else tuple((c, c) for c in keys)
        if (not mapping or any(a not in shared or b not in columns for a, b in mapping)
                or (not declared and len(mapping) != 1)):
            continue
        local_keys, remote_keys = map(list, zip(*mapping))
        key = local_keys[0]
        if timestamps and (len(timestamps) != 1 or len(time_columns) != 1
                           or columns[timestamps[0]] == "date"):
            continue
        payload = [c for c, dtype in columns.items() if c not in excluded | {*remote_keys, *timestamps}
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
        aux = read(relation, fields=[*remote_keys, *timestamps, *payload], limit=_MAX_AUX_ROWS + 1,
                   key=remote_keys[0] if len(mapping) == 1 else None, values=keys_used, window=window)
        if aux is None:
            report.append({"relation": relation, "status": "read_failed"})
            continue
        source_keys = [*remote_keys, *timestamps]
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
        if aux.empty:
            report.append({"relation": relation, "status": "empty"})
            continue
        duplicated = aux.duplicated(source_keys, keep=False)
        duplicate_rows = int(duplicated.sum())
        conflicts = {}
        if duplicate_rows:
            grouped = aux.groupby(source_keys, sort=False, observed=True)
            resolved = {}
            for col in payload:
                if pd.api.types.is_numeric_dtype(aux[col]) and not pd.api.types.is_bool_dtype(aux[col]):
                    resolved[col] = grouped[col].median()
                else:
                    conflict = grouped[col].nunique() > 1
                    if conflict.any():
                        conflicts[col] = round(float(conflict.mean()), 4)
                    resolved[col] = grouped[col].first().mask(conflict)
            lookup = pd.DataFrame(resolved)
        else:
            lookup = aux.set_index(source_keys)[payload]

        names = [f"db_{relation[0]}_{relation[1]}_{c}" for c in payload]
        age_name = f"db_{relation[0]}_{relation[1]}___hours_since_bucket_end" if timestamps else None
        output_names = [*names, age_name] if age_name else names
        if len(set(output_names)) != len(output_names) or set(output_names) & (set(train.columns) | set(test.columns)):
            report.append({"relation": relation, "status": "name_collision"})
            continue
        coverage, recovered, age_summary = [], [], []
        for frame in (train, test):
            if timestamps:
                event = pd.to_datetime(frame[time_columns[0]], utc=True, errors="coerce")
                # A bucket's end must be strictly before the event.
                hour = (event - pd.Timedelta(nanoseconds=1)).dt.floor("h") - pd.Timedelta(hours=1)
                found = pd.Series(False, index=frame.index)
                matched_hour = hour.where(found)
                exact = 0
                for offset in _HISTORY_OFFSETS:
                    candidate = hour - pd.Timedelta(hours=offset)
                    query = pd.MultiIndex.from_arrays([frame[key], candidate])
                    hits = ~found & query.isin(lookup.index)
                    if offset == 0:
                        exact = int(hits.sum())
                    matched_hour = matched_hour.where(~hits, candidate)
                    found |= hits
                query = pd.MultiIndex.from_arrays([frame[key], matched_hour])
                recovered.append(int(found.sum()) - exact)
                age = (event - matched_hour).dt.total_seconds() / 3600 - 1
                frame[age_name] = age
                observed = age.dropna()
                age_summary.append({p: round(float(observed.quantile(q)), 3)
                                    for p, q in (("median", .5), ("p95", .95), ("max", 1.0))}
                                   if not observed.empty else {})
            else:
                query = (pd.Index(frame[key]) if len(mapping) == 1
                         else pd.MultiIndex.from_frame(frame[local_keys]))
            coverage.append(round(float(query.isin(lookup.index).mean()), 4))
            values = lookup.reindex(query).set_axis(names, axis=1)
            values.index = frame.index
            frame[names] = values
        report.append({"relation": relation, "status": "joined", "keys": source_keys, "key_mapping": list(mapping),
                       "key_source": "foreign_key" if declared else "name",
                       "coverage_train_test": coverage, "features": len(output_names),
                       "feature_columns": output_names,
                       "age_column": age_name, "age_hours_train_test": age_summary,
                       "categorical_conflict_share_by_column": conflicts,
                       "duplicate_source_rows": duplicate_rows,
                       "older_matches_train_test": recovered})
    return report
