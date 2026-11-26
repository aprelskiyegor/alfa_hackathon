"""Read the current task's base tables under a read-only PostgreSQL snapshot."""
import os
import sys
import time

import pandas as pd


def enabled():
    return "PGDATABASE" in os.environ


def read_task_tables(*, database_template, local_template=None, on_base=None):
    from agent_relational import _HISTORY_OFFSETS, enrich

    import psycopg
    from psycopg import sql

    with psycopg.connect(connect_timeout=10) as conn:
        conn.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY")
        conn.execute("SET LOCAL statement_timeout = '60s'")
        rows = conn.execute("""
            SELECT table_schema, table_name, column_name, data_type
            FROM information_schema.columns
            WHERE table_schema NOT IN ('pg_catalog', 'information_schema')
              AND table_schema NOT LIKE 'pg_temp_%'
            ORDER BY table_schema, table_name, ordinal_position
        """)
        tables = {}
        for schema, table, column, dtype in rows:
            tables.setdefault((schema, table), {})[column] = dtype

        def resolve(name):
            matches = [key for key in tables if key[1] == name]
            if len(matches) != 1:
                raise ValueError(f"Ожидалась одна доступная таблица {name}, найдено {len(matches)}")
            return matches[0]

        def read(relation, *, fields=None, limit=None, key=None, values=None, window=None):
            started = time.monotonic()
            print(f"PostgreSQL: чтение {relation[0]}.{relation[1]}", file=sys.stderr, flush=True)
            projection = sql.SQL(", ").join(map(sql.Identifier, fields)) if fields else sql.SQL("*")
            query = sql.SQL("SELECT {} FROM {}").format(projection, sql.Identifier(*relation))
            params = []
            if window is not None:
                clock, key_values, hour_values = window
                casts = {"text": "text", "character varying": "text", "character": "text",
                         "bigint": "bigint", "integer": "integer", "smallint": "smallint",
                         "timestamp without time zone": "timestamp",
                         "timestamp with time zone": "timestamptz"}
                key_type = sql.SQL(casts[tables[relation][key]])
                hour_type = sql.SQL(casts[tables[relation][clock]])
                query += sql.SQL(
                    " WHERE ({}, {}) IN (SELECT k, h - back * interval '1 hour' "
                    "FROM unnest(%s::{}[], %s::{}[]) AS requested(k,h) "
                    "CROSS JOIN generate_series(0, %s) AS offsets(back))"
                ).format(sql.Identifier(key), sql.Identifier(clock), key_type, hour_type)
                params.extend((key_values, hour_values, _HISTORY_OFFSETS.stop - 1))
            elif key is not None:
                query += sql.SQL(" WHERE {} = ANY(%s)").format(sql.Identifier(key))
                params.append(values)
            if limit is not None:
                query += sql.SQL(" LIMIT {}").format(sql.Literal(limit))
            with conn.transaction(), conn.cursor(name="agent_table") as cursor:
                cursor.execute(query, params)
                columns = [column.name for column in cursor.description]
                blocks = [pd.DataFrame.from_records(batch, columns=columns, coerce_float=True)
                          for batch in iter(lambda: cursor.fetchmany(10000), [])]
            frame = pd.concat(blocks, ignore_index=True) if blocks else pd.DataFrame(columns=columns)
            print(f"PostgreSQL: {relation[1]}, {len(frame)} строк за {time.monotonic() - started:.1f} с",
                  file=sys.stderr, flush=True)
            return frame

        train, test = read(resolve("train")), read(resolve("test"))
        # A relation has no prescribed row order. Use the supplied CSV whenever available.
        sample = read(resolve("sample_submission")) if database_template else None
        template = sample if database_template else local_template
        excluded = (set(template.columns) if template is not None else set()) | (set(train) - set(test))
        if on_base is not None:
            on_base(train, test, template, tables)

        def read_aux(relation, **kwargs):
            try:
                return read(relation, **kwargs)
            except psycopg.Error as exc:
                print(f"PostgreSQL: пропущена {relation[1]} ({type(exc).__name__})",
                      file=sys.stderr, flush=True)
                return None

        foreign_keys = {}
        for schema, parent, local, remote in conn.execute("""
            SELECT ns.nspname, dst.relname,
                   array_agg(a.attname ORDER BY k.ord), array_agg(b.attname ORDER BY k.ord)
            FROM pg_catalog.pg_constraint c
            JOIN pg_catalog.pg_class src ON src.oid = c.conrelid
            JOIN pg_catalog.pg_namespace sn ON sn.oid = src.relnamespace
            JOIN pg_catalog.pg_class dst ON dst.oid = c.confrelid
            JOIN pg_catalog.pg_namespace ns ON ns.oid = dst.relnamespace
            CROSS JOIN LATERAL unnest(c.conkey, c.confkey) WITH ORDINALITY k(srcnum, dstnum, ord)
            JOIN pg_catalog.pg_attribute a ON a.attrelid = src.oid AND a.attnum = k.srcnum
            JOIN pg_catalog.pg_attribute b ON b.attrelid = dst.oid AND b.attnum = k.dstnum
            WHERE c.contype = 'f' AND (sn.nspname, src.relname) IN ((%s,%s), (%s,%s))
            GROUP BY c.oid, ns.nspname, dst.relname, src.relname
        """, (*resolve("train"), *resolve("test"))):
            foreign_keys.setdefault((schema, parent), set()).add(tuple(zip(local, remote)))
        report = enrich(train, test, tables, read_aux, excluded=excluded | {"id"},
                        foreign_keys=foreign_keys)
    return train, test, sample, tables, report
