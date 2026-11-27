"""Очистка значений до любых моделей: правила выводятся по train и одинаково применяются к train и test.

Что делаем автоматически (то, что почти никогда не вредит):
  - пробелы по краям строк, служебные «пустые» строки («N/A», «?», «null», «-», «#N/A»…) -> пропуск;
  - числа, записанные текстом («1,234», «$5.20», «12%», «3,5»), -> число; остаток, не разобравшийся как число, -> пропуск;
  - одна категория в разном написании («Male», «male », «MALE») -> самое частое написание в train;
  - ±inf -> пропуск; заглушки вроде -999 / 99999 на краю шкалы, далеко от остальных значений, -> пропуск;
  - строки train без таргета удаляются (их нельзя ни обучить, ни оценить); таргет-текст регрессии -> число.
Что только показываем LLM в отчёте (решение — за ней, проверка — по валидации):
  точные дубли строк train (в событийных данных законны), выбросы таргета, отрицательные значения у
  признаков, которые почти всегда положительны.

id и строки test не трогаем никогда: их число и порядок нужны в submission.
Вызов один: clean_values(train, test, id_col, target) -> отчёт; train/test меняются на месте.
"""

from __future__ import annotations

import os
import re

import numpy as np
import pandas as pd

MISSING_TOKENS = {"", "na", "n/a", "n.a.", "nan", "null", "none", "nil", "?", "??", "-", "--", "—", "–", ".",
                  "missing", "#n/a", "#na", "#value!", "#div/0!", "#ref!", "undefined", "not available",
                  # русские заглушки: «н/д» в 5% строк не давало распознать числовую колонку (доход «15 833,7»)
                  "н/д", "нд", "н.д.", "н/a", "нет данных", "не указано", "неизвестно", "пусто", "-нет-"}  # «нет» не трогаем: это значение да/нет
SENTINELS = [-1, -9, -99, -999, -9999, -99999, 99, 999, 9999, 99999, 999999, 9999999]
_CURRENCY = re.compile(r"[\s $€£₽¥]|руб\.?$|rub$|usd$", re.IGNORECASE)
_THOUSANDS = re.compile(r"^[-+]?\d{1,3}(,\d{3})+(\.\d+)?$")
_DECIMAL_COMMA = re.compile(r"^[-+]?\d+,\d+$")


def _is_text(s: pd.Series) -> bool:
    return pd.api.types.is_object_dtype(s) or pd.api.types.is_string_dtype(s)


def _as_text(s: pd.Series) -> pd.Series:
    # object, а не исходный dtype: в test столбец может быть целиком пустым (float NaN), а .str у float падает
    return s.astype(object).where(s.isna(), s.astype(str))


def _strip_missing(s: pd.Series) -> tuple[pd.Series, int]:
    """Пробелы по краям и служебные пустые строки -> NaN. Возвращает (столбец, сколько стало пропусками)."""
    text = _as_text(s).str.strip()
    bad = text.str.lower().isin(MISSING_TOKENS) & s.notna()
    return text.mask(bad), int(bad.sum())


def parse_number(s: pd.Series) -> pd.Series:
    """Текст -> число без вырезания произвольных букв: только валюта, %, пробелы и разделители тысяч."""
    text = _as_text(s).str.replace(_CURRENCY, "", regex=True)
    text = text.str.rstrip("%")  # масштаб процентов не меняем: деревьям он безразличен
    text = text.where(~text.str.match(_THOUSANDS, na=False), text.str.replace(",", "", regex=False))
    text = text.where(~text.str.match(_DECIMAL_COMMA, na=False), text.str.replace(",", ".", regex=False))
    return pd.to_numeric(text, errors="coerce")


def _canonical(train_s: pd.Series) -> dict:
    """Ключ (нижний регистр, схлопнутые пробелы) -> самое частое написание в train."""
    counts = train_s.dropna().astype(str).value_counts()
    out = {}
    for value, _ in counts.items():  # value_counts уже по убыванию: первое встреченное — самое частое
        out.setdefault(" ".join(value.lower().split()), value)
    return out


def _unify_case(train_s, test_s):
    canon = _canonical(train_s)
    if len(canon) >= train_s.dropna().nunique():
        return train_s, test_s, 0

    def apply(s):
        key = _as_text(s).str.lower().str.split().str.join(" ")
        return s.where(s.isna() | ~key.isin(canon), key.map(canon))

    before = train_s.dropna().nunique()
    train_s, test_s = apply(train_s), apply(test_s)
    return train_s, test_s, int(before - train_s.dropna().nunique())


def _sentinel(train_s: pd.Series, test_s: pd.Series):
    """Заглушка: значение из SENTINELS на краю шкалы, ≥0.3% строк, отделено от остальных большим разрывом."""
    values = train_s.dropna()
    if len(values) < 50 or values.nunique() < 5:
        return None
    for v in SENTINELS:
        share = float((values == v).mean())
        if share < 0.003:
            continue
        rest = values[values != v]
        if v < 0 and v == values.min() and rest.min() >= 0:
            return v
        if v > 0 and v == values.max() and rest.max() <= v / 3:
            return v
    return None


def clean_values(train: pd.DataFrame, test: pd.DataFrame, id_col, target, numeric_share: float = 0.95) -> dict:
    if os.getenv("AGENT_CLEAN", "1") == "0":  # для сравнения «с очисткой / без»
        return {}
    report = {"missing_tokens": {}, "text_to_number": {}, "unified_spelling": {}, "sentinels_to_nan": {},
              "inf_to_nan": {}, "dropped_constant": [], "target": {}, "notes": []}
    cols = [c for c in train.columns if c not in (id_col, target) and c in test.columns]

    for c in cols:
        tr, te = train[c], test[c]
        if _is_text(tr) or _is_text(te):
            tr, n1 = _strip_missing(tr)
            te, n2 = _strip_missing(te)
            if n1 + n2:
                report["missing_tokens"][c] = n1 + n2
            nn_tr, nn_te = tr.dropna(), te.dropna()
            if len(nn_tr):
                num_tr, num_te = parse_number(tr), parse_number(te)
                ok_tr = num_tr.notna().sum() / len(nn_tr)
                ok_te = num_te.notna().sum() / max(len(nn_te), 1)
                if ok_tr >= numeric_share and ok_te >= numeric_share - 0.05:
                    lost = int(tr.notna().sum() - num_tr.notna().sum() + te.notna().sum() - num_te.notna().sum())
                    report["text_to_number"][c] = {"unparsed_to_nan": lost}
                    tr, te = num_tr, num_te
                else:
                    if ok_tr >= 0.5:
                        odd = nn_tr[num_tr.loc[nn_tr.index].isna()].astype(str)
                        report["notes"].append(
                            f"{c}: {ok_tr:.0%} значений — числа, остальные нет (например {odd.head(3).tolist()}); "
                            "оставлен категорией — возможно, числа с единицами измерения или мусором")
                    tr, te, merged = _unify_case(tr, te)
                    if merged:
                        report["unified_spelling"][c] = merged
        if (pd.api.types.is_numeric_dtype(tr) and pd.api.types.is_numeric_dtype(te)
                and not pd.api.types.is_bool_dtype(tr) and not pd.api.types.is_bool_dtype(te)):
            inf = int(np.isinf(tr.astype(float)).sum() + np.isinf(te.astype(float)).sum())
            if inf:
                tr = tr.astype(float).replace([np.inf, -np.inf], np.nan)
                te = te.astype(float).replace([np.inf, -np.inf], np.nan)
                report["inf_to_nan"][c] = inf
            v = _sentinel(tr, te)
            if v is not None:
                report["sentinels_to_nan"][c] = {"value": v, "share_train": round(float((tr == v).mean()), 4)}
                tr, te = tr.mask(tr == v), te.mask(te == v)
        train[c], test[c] = tr, te
        if train[c].nunique(dropna=False) <= 1:
            report["dropped_constant"].append(c)
    if report["dropped_constant"]:
        train.drop(columns=report["dropped_constant"], inplace=True)
        test.drop(columns=report["dropped_constant"], inplace=True)

    # --- таргет ---
    y = train[target]
    if _is_text(y):
        y, n = _strip_missing(y)
        if n:
            report["target"]["missing_tokens"] = n
        num = parse_number(y)
        if num.notna().sum() == y.notna().sum() and (num.dropna() % 1 == 0).all():
            y = num  # целые текстом («0»/«1», «12») -> int ниже, после удаления строк без таргета
            report["target"]["text_to_int"] = True
        elif num.notna().sum() >= numeric_share * max(y.notna().sum(), 1) and _looks_continuous(num):
            report["target"]["text_to_number"] = int(y.notna().sum() - num.notna().sum())
            y = num
        else:
            canon = _canonical(y)
            if len(canon) < y.dropna().nunique():
                key = y.str.lower().str.split().str.join(" ")
                report["target"]["unified_spelling"] = {str(k): v for k, v in canon.items()}
                y = y.where(y.isna(), key.map(canon))
    elif pd.api.types.is_numeric_dtype(y) and np.isinf(y.astype(float)).any():
        y = y.astype(float).replace([np.inf, -np.inf], np.nan)
    train[target] = y
    empty = train[target].isna()
    if empty.any():
        report["target"]["dropped_rows_without_target"] = int(empty.sum())
        train.drop(index=train.index[empty], inplace=True)
    train.reset_index(drop=True, inplace=True)
    if report["target"].get("text_to_int"):
        train[target] = train[target].astype("int64")
    elif pd.api.types.is_float_dtype(train[target]) and len(train) and np.allclose(train[target], np.round(train[target])) \
            and train[target].nunique() <= 30:
        # Метки классов, прочитанные как float (пустые таргеты в CSV, bool из БД): иначе в ответе «1.0» вместо «1»
        train[target] = train[target].round().astype("int64")

    # --- только отчёт ---
    feats = [c for c in cols if c in train.columns]
    dup = train.duplicated(subset=feats + [target]) if feats else pd.Series(False, index=train.index)
    if dup.any():
        report["notes"].append(f"точных дублей строк train: {int(dup.sum())} ({dup.mean():.1%}); не удалены — "
                               "в событийных данных повторы законны")
    for c in feats:
        s = train[c]
        # bool — тоже numeric для pandas, но quantile на bool падает (TypeError), и вся очистка отменялась
        if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s) and s.notna().sum() > 50:
            neg = float((s < 0).mean())
            if 0 < neg < 0.02:
                report["notes"].append(f"{c}: {neg:.1%} отрицательных значений при положительных остальных — "
                                       "возможна ошибка ввода (кандидат на to_nan)")
            q1, q99 = s.quantile([0.01, 0.99])
            wild = float(((s > q99 + 10 * (q99 - q1)) | (s < q1 - 10 * (q99 - q1))).mean()) if q99 > q1 else 0.0
            if wild > 0:
                report["notes"].append(f"{c}: {wild:.2%} значений далеко за 1–99 перцентилями — возможны опечатки")
    report = {k: v for k, v in report.items() if v}
    return report


def _looks_continuous(num: pd.Series) -> bool:
    """Числовой таргет из текста — это регрессия, если значений много (иначе это метки классов вида «1»/«0»)."""
    return num.dropna().nunique() > 30


def summary(report: dict) -> str:
    if report.get("error"):
        return f"очистка пропущена из-за ошибки: {report['error']}"
    parts = []
    names = {"missing_tokens": "служебные пустые строки -> NaN", "text_to_number": "текст -> число",
             "unified_spelling": "одно значение в разном написании", "sentinels_to_nan": "заглушки -> NaN",
             "inf_to_nan": "inf -> NaN", "dropped_constant": "удалены постоянные"}
    for key, title in names.items():
        if report.get(key):
            parts.append(f"{title}: {list(report[key])[:8] if not isinstance(report[key], list) else report[key][:8]}")
    if report.get("target"):
        parts.append(f"таргет: {report['target']}")
    return "; ".join(parts) or "значения чистые"
