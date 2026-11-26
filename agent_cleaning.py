"""Conservative, train-defined value normalization for shared feature columns."""
import numpy as np
import pandas as pd


def _tokens(series):
    text = series.astype("string").str.strip()
    return text.mask(text.str.casefold().isin({"", "?", "n/a", "null", "nan", "#n/a"}))


def clean_features(train, test, skip, dictionary):
    audit = {}
    for col in train.columns.intersection(test.columns):
        if col in skip:
            continue
        original = train[col]
        if pd.api.types.is_float_dtype(original):
            count = sum(int(frame[col].isin([np.inf, -np.inf]).sum()) for frame in (train, test))
            if count:
                for frame in (train, test):
                    frame[col] = frame[col].replace([np.inf, -np.inf], np.nan)
                audit[col] = {"infinite_to_missing": count}
            continue
        if not (pd.api.types.is_object_dtype(original) or pd.api.types.is_string_dtype(original)
                or isinstance(original.dtype, pd.CategoricalDtype)):
            continue
        present = original.dropna()
        if present.empty or not present.map(lambda value: isinstance(value, str)).all():
            continue
        left, right = _tokens(original), _tokens(test[col])
        observed = left.dropna()
        if observed.empty:
            train[col], test[col] = left.astype(object), right.astype(object)
            audit[col] = {"all_train_values_missing": True}
            continue
        declared = str(dictionary.get(col, {}).get("dtype", "")).lower()
        protected = ("categ" in declared or "string" in declared or col.lower().endswith(("_id", "_code"))
                     or observed.str.match(r"^[+-]?0\d").any())
        percent = observed.str.endswith("%").all()
        values = observed.str.removesuffix("%") if percent else observed
        comma = values.str.fullmatch(r"[+-]?\d+,\d{1,2}").any() and not values.str.contains(r"\.").any()
        def numeric(s):
            if percent:
                s = s.where(s.str.endswith("%")).str.removesuffix("%")
            if comma:
                s = s.str.replace(",", ".", regex=False)
            result = pd.to_numeric(s, errors="coerce").astype(float).replace([np.inf, -np.inf], np.nan)
            return result / 100 if percent else result

        if not protected and numeric(observed).notna().all():
            train[col], test[col] = numeric(left), numeric(right)
            audit[col] = {"numeric_from_text": True, "percent": bool(percent),
                          "unparsed_test": int((right.notna() & test[col].isna()).sum())}
        else:
            # Preserve potentially case-sensitive codes. Merge spelling only where train
            # already contains a mixed-case word and another spelling of the same word.
            freq = observed.value_counts()
            groups = {}
            for word in freq.index:
                if len(word) >= 3 and word.isalpha():
                    groups.setdefault(word.casefold(), []).append(word)
            aliases = {} if protected or observed.nunique() > 200 else {
                key: words[0] for key, words in groups.items()
                if len(words) > 1 and any(w.istitle() for w in words)}
            changed = 0
            for frame, tokens in ((train, left), (test, right)):
                normalized = tokens.str.casefold().map(aliases).fillna(tokens) if aliases else tokens
                old = frame[col].astype("string")
                changed += int((old.ne(normalized).fillna(False) | (old.isna() != normalized.isna())).sum())
                frame[col] = normalized.astype(object).where(normalized.notna(), np.nan)
            if changed:
                audit[col] = {"normalized_values": changed, "category_alias_groups": len(aliases)}
    return audit
