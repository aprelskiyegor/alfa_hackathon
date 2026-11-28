"""База знаний для LLM: короткие советы по форме данных и метрике.

Хранится строками в .py, а не в .md: в ZIP финала кладутся только .py-модули в корне.
Правило для правок: каждый совет должен ссылаться на то, что агент умеет выполнить (операции из
OPS_DOC/TARGET_OPS_DOC, поля спецификации, params семейства). Совет «сделай X» без операции для X
приводит к невыполнимым предложениям. Выключить целиком: AGENT_KNOWLEDGE=0; прежняя версия текстов: AGENT_KNOWLEDGE=v1.

В запрос попадают только подходящие разделы (select), а не всё — промпт и так большой.
"""

from __future__ import annotations

import copy
import json
import math
import os

SECTIONS = {
    "cleaning": (
        "Данные уже очищены автоматически (см. data_profile.automatic_cleaning): служебные пустые строки, числа "
        "текстом, разное написание одной категории, inf, заглушки вроде -999. Не предлагай это повторно. Что "
        "осталось на тебе: значения, невозможные по смыслу (отрицательный возраст, 0 у цены). Они часто сами "
        "несут сигнал (нулевая цена = нет оценки), поэтому to_nan проверяй отдельным опытом и не удаляй исходные "
        "столбцы вместе с ним — на Kick to_nan нулевых цен + drop цен проиграл ratio с сохранёнными нулями; "
        "столбцы «почти числа» из notes (число с единицами, «44 years») разбери в custom в новый числовой "
        "признак; категории с опечатками, которые не совпали по регистру — freq_encode или combine "
        "не лечат, лучше drop признака, если он шумит; заметки automatic_cleaning.notes — кандидаты на проверку. "
        "Если пропуски информативны (их доля различается между классами), добавь missing_flags."
    ),
    "time": (
        "Валидация по времени: признаки должны знать только прошлое. Для повторяющихся сущностей (пользователь, "
        "объект, район) сильнее всего target_lag и target_encode по ключу сущности — они считаются без утечки "
        "внутри фолда. group_stats по сущности даёт отклонение от её обычного поведения. Если test в другом "
        "периоде, абсолютные даты (год, ts_days) могут не переноситься: проверь drop таких признаков."
    ),
    "entity": (
        "Найден ключ сущности (data_profile.entity_keys): target_encode по нему и по его сочетаниям с важными "
        "категориями — первый кандидат; для регрессии с повторами сущности — offset=lag."
    ),
    "average_precision": (
        "Метрика AP: важен только порядок вероятностей положительного класса, порог не нужен. class_weight=balanced "
        "иногда портит ранжирование — проверяй, а не включай по умолчанию. Полезны признаки частоты/давности "
        "событий сущности (target_lag, group_stats, freq_encode)."
    ),
    "roc_auc": (
        "Метрика ROC-AUC: важен только порядок вероятностей; калибровка и порог не влияют, class_weight обычно "
        "не помогает."
    ),
    "f1": (
        "F1: порог подбирает агент; class_weight=balanced или sqrt_balanced для редкого класса стоит проверить."
    ),
    "mae": (
        "Метрика MAE: оптимум — медиана, не среднее. Целевая функция L1 (lightgbm objective=l1 / regression_l1, "
        "catboost loss_function=MAE) обычно лучше L2. target_transform=log1p сдвигает прогноз к медиане по логу — "
        "при скошенном таргете может помочь, но проверяй по MAE на исходной шкале."
    ),
    "rmse": (
        "Метрика RMSE: штрафует крупные ошибки; при сильно скошенном положительном таргете проверь "
        "target_transform=log1p или gamma (только lightgbm)."
    ),
    "small": (
        "Данных мало: сильные регуляризации (min_child_samples, l2, малая глубина), меньше признаков; "
        "разница между опытами меньше разброса fold_scores — это шум."
    ),
    "skewed_features": (
        "Деревьям монотонные преобразования признаков (log1p, Box-Cox, ранги) не нужны — порядок значений тот же. "
        "log1p признаков имеет смысл только для family=linear. Обратное бывает полезно: число с небольшим набором "
        "повторяющихся значений (суммы, коды) как категория — target_encode или freq_encode по нему; на Adult "
        "capital-gain категорией дал AP +0.006 у CatBoost."
    ),
}

# Версия 2 (по статистике 84 предложений LLM на Adult/Kick: drop 3 улучшения из 23, custom 3 из 8,
# target_encode 3 из 18). AGENT_KNOWLEDGE=v1 — прежние тексты, для A/B.
V2 = {
    "time": (
        "Валидация по времени: признаки должны знать только прошлое. Для повторяющихся сущностей (пользователь, "
        "объект, район) сильнее всего target_lag и target_encode по ключу сущности — они считаются без утечки "
        "внутри фолда. group_stats по сущности даёт отклонение от её обычного поведения. Сдвиг дат и id между "
        "train и test при такой валидации ожидаем и сам по себе не повод для drop: фолды уже устроены так же, "
        "и fold_scores это учитывают. Удаляй признак, только если он явно не переносится (абсолютный год, "
        "счётчик), и одним опытом, не вместе с другими изменениями."
    ),
    "search": (
        "Что чаще окупается в таких задачах: новый признак из смысла данных в custom (разбор текста в число, "
        "отношения и разности связанных величин — цена к оценке, сумма к доходу), target_encode по сильной "
        "категории или паре категорий, настройка params лучшего семейства. Что редко окупается: drop признаков "
        "по важности или по сдвигу (улучшал примерно 1 опыт из 8) — деревья сами игнорируют слабые признаки. "
        "Если два-три опыта одной операции подряд не улучшили метрику, переходи к другой операции."
    ),
}


def select(task: dict, profile: dict, validation_kind: str) -> dict:
    version = os.getenv("AGENT_KNOWLEDGE", "v2")
    if version == "0":
        return {}
    sections = SECTIONS if version == "v1" else {**SECTIONS, **V2}
    keys = []
    if profile.get("automatic_cleaning"):  # раздел утверждает, что данные очищены, — только если это правда
        keys.append("cleaning")
    if str(validation_kind).startswith("time"):
        keys.append("time")
    if profile.get("entity_keys"):
        keys.append("entity")
    metric = task.get("metric", "")
    keys.append({"macro_f1": "f1", "weighted_f1": "f1", "f1": "f1", "rmsle": "rmse"}.get(metric, metric))
    if profile.get("train_rows", 10**9) < 3000:
        keys.append("small")
    keys.append("skewed_features")
    keys.append("search")
    return {k: sections[k] for k in keys if k in sections}


_ORDER = ("entity_lag", "gamma_tail", "rare_class_weights", "feature_shift")


def _dump(value) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str)


def _number(value) -> bool:
    return isinstance(value, (int, float)) and math.isfinite(float(value))


def _copy_spec(run):
    spec = run.get("spec") if isinstance(run, dict) else None
    return copy.deepcopy(spec) if isinstance(spec, dict) else None


def _candidate_status(state, candidate):
    """Classify only a treatment/control pair on the current exact base and folds."""
    validation = state.get("validation") or {}
    fingerprint = validation.get("fold_fingerprint")
    best_spec = (state.get("best") or {}).get("spec")
    if not fingerprint or not isinstance(best_spec, dict):
        return "fresh", None

    controls, treatments, failed = [], [], False
    for run in state.get("history") or []:
        if not isinstance(run, dict) or run.get("fold_fingerprint") != fingerprint:
            continue
        spec = _copy_spec(run)
        if spec is None:
            continue
        if _dump(spec) == _dump(candidate):
            if run.get("status") == "ok":
                values = run.get("fold_scores")
                if isinstance(values, list) and values and all(_number(v) for v in values):
                    treatments.append([float(v) for v in values])
            else:
                failed = True
        elif _dump(spec) == _dump(best_spec) and run.get("status") == "ok":
            values = run.get("fold_scores")
            if isinstance(values, list) and values and all(_number(v) for v in values):
                controls.append([float(v) for v in values])

    pairs = [(t, c) for t in treatments for c in controls if len(t) == len(c)]
    if pairs:
        maximize = bool((state.get("task") or {}).get("maximize", False))
        deltas = [(tv - cv) if maximize else (cv - tv)
                  for treatment, control in pairs for tv, cv in zip(treatment, control)]
        if deltas and all(d > 0 for d in deltas):
            return "confirmed_positive", sum(deltas) / len(deltas)
        if deltas and all(d < 0 for d in deltas):
            return "confirmed_negative", sum(deltas) / len(deltas)
        return "mixed", 0.0
    return ("failed", None) if failed else ("fresh", None)


def _rank(status, magnitude):
    # Every eligible recipe remains available. Evidence changes order only.
    weights = {"fresh": 5, "failed": 4, "confirmed_positive": 3, "mixed": 2,
               "confirmed_negative": 1}
    return weights[status], abs(magnitude or 0.0) if status == "confirmed_positive" else 0.0


def _feature_op(spec, op):
    updated = copy.deepcopy(spec)
    features = updated.get("features")
    if not isinstance(features, list) or op not in features:
        return None
    features.remove(op)
    updated["features"] = features
    return updated


def _tail_values(diagnostics):
    bins = []
    for item in diagnostics.get("error_by_target_decile") or []:
        if not isinstance(item, dict):
            continue
        y = item.get("mean_y")
        residual = item.get("mean_residual(y-pred)")
        if _number(y) and _number(residual):
            bins.append((float(y), float(residual)))
    bins.sort(key=lambda row: row[0])
    return bins[-2:] if len(bins) >= 2 else []


def _hint(id_, facts, text, status, magnitude=None):
    rank = _rank(status, magnitude)
    if status == "confirmed_positive":
        facts.append(f"На текущей базовой спецификации и том же fingerprint все парные фолды улучшились; средний прирост метрики={magnitude:.6g}.")
    elif status == "confirmed_negative":
        facts.append(f"На текущей базовой спецификации и том же fingerprint все парные фолды ухудшились; среднее изменение метрики={magnitude:.6g}.")
    elif status == "mixed":
        facts.append("На текущей базовой спецификации и том же fingerprint парные фолды дали смешанное направление.")
    elif status == "failed":
        facts.append("Предыдущий запуск этого варианта на текущей базовой спецификации и том же fingerprint завершился ошибкой.")
    return {"id": id_, "facts": facts, "text": text, "_rank": rank}


def select_hints(state: dict, role: str) -> list[dict]:
    """Return up to two applicable, stable-ranked recipes for the LLM role."""
    if role != "llm" or not isinstance(state, dict):
        return []
    task = state.get("task") or {}
    profile = state.get("profile") or {}
    target = profile.get("target") or {}
    validation = state.get("validation") or {}
    best = state.get("best") or {}
    best_spec = best.get("spec") if isinstance(best.get("spec"), dict) else {}
    diagnostics = best.get("diagnostics") or {}
    candidates = []

    # Repeated entity keys are alternatives. If one was tested on this exact base,
    # an untouched key gets higher priority than repeating it.
    if task.get("task_type") == "regression" and validation.get("kind") == "time":
        keys = [key for key in profile.get("entity_keys", []) if isinstance(key, dict)
                and key.get("train_rows_repeated", 0) > 0
                and key.get("test_rows_with_known_key", 0) > 0
                and isinstance(key.get("cols"), list) and key["cols"]]
        for key in keys:
            cols = key["cols"]
            op = {"op": "target_lag", "cols": cols}
            already_present = op in (best_spec.get("features") or [])
            if already_present:
                treatment = _feature_op(best_spec, op)
            else:
                treatment = copy.deepcopy(best_spec)
                treatment["features"] = list(treatment.get("features") or []) + [op]
            status, magnitude = _candidate_status(state, treatment)
            label = ", ".join(map(str, cols))
            coverage = float(key["test_rows_with_known_key"])
            repeated = float(key["train_rows_repeated"])
            candidates.append(_hint("entity_lag",
                [f"Ключ {label}: повторяется в train у {repeated:.0%} строк и известен для {coverage:.0%} строк test."],
                (f"Проверь удаление target_lag по ключу {label} парно с текущей спецификацией: прошлое значение могло не помогать. Используй только если прошлый таргет доступен в момент предсказания." if already_present else
                 f"Проверь target_lag по ключу {label}: используй только если прошлое значение таргета доступно в момент предсказания. Повторяемость ключа сама по себе не гарантирует стабильный уровень во времени."),
                status, magnitude) | {"_key_rank": (status == "fresh", coverage, repeated, _dump(cols))})
        if candidates and candidates[-1]["id"] == "entity_lag":
            entity = [c for c in candidates if c["id"] == "entity_lag"]
            preferred = max(entity, key=lambda h: (h["_key_rank"][0], *h["_rank"], *h["_key_rank"][1:]))
            candidates = [c for c in candidates if c["id"] != "entity_lag"] + [preferred]

    # Gamma applies only to positive, skewed regression RMSE with observed
    # underprediction in both highest-mean numeric target bins.
    tail = _tail_values(diagnostics)
    if (task.get("task_type") == "regression" and task.get("metric") == "rmse"
            and _number(target.get("skew")) and float(target["skew"]) > 1
            and _number(target.get("min")) and float(target["min"]) > 0
            and len(tail) == 2 and all(residual > 0 for _, residual in tail)):
        gamma_already = best_spec.get("target_transform") == "gamma"
        if best_spec.get("family", "lightgbm") == "lightgbm":
            treatment = copy.deepcopy(best_spec)
            # If Gamma is already the base, pair its removal against the exact
            # current LightGBM configuration; otherwise add Gamma as one factor.
            treatment["target_transform"] = ("none" if best_spec.get("target_transform") == "gamma" else "gamma")
            status, magnitude = _candidate_status(state, treatment)
        else:
            # Switching family and objective together is not a controlled pair.
            status, magnitude = "fresh", None
        values = "; ".join(f"mean_y={y:g}, mean(y−pred)={res:g}" for y, res in tail)
        gamma_text = ("Текущая модель уже использует LightGBM Gamma: проверь target_transform=none на тех же фолдах, чтобы оценить эффект Gamma. Сравни RMSE верхнего хвоста и overall RMSE." if gamma_already else
                      "Сравни LightGBM Gamma с исходным LightGBM на тех же фолдах. Проверь RMSE верхнего хвоста и overall RMSE: Gamma может поднять прогнозы хвоста, но ухудшить общую ошибку.")
        candidates.append(_hint("gamma_tail",
            [f"Профиль таргета: min={float(target['min']):g}, skew={float(target['skew']):g}.",
             f"Два верхних numeric mean_y бина: {values} (оба residual положительны)."],
            gamma_text,
            status, magnitude))

    if task.get("task_type") == "classification":
        counts = target.get("class_counts") or {}
        if counts and all(_number(n) for n in counts.values()):
            largest = max(float(n) for n in counts.values())
            rare = {str(cls) for cls, n in counts.items() if float(n) <= largest * 0.2}
            per_class = [d for d in diagnostics.get("per_class", []) if isinstance(d, dict)
                         and d.get("support", 0) > 0 and _number(d.get("f1"))]
            mean_f1 = sum(float(d["f1"]) for d in per_class) / len(per_class) if per_class else None
            weak = [d for d in per_class if str(d.get("class")) in rare and mean_f1 is not None
                    and float(d["f1"]) < mean_f1]
            imbalance = target.get("imbalance_ratio", 1)
            if _number(imbalance) and float(imbalance) >= 5 and weak:
                cls = min(weak, key=lambda d: (float(d["f1"]), str(d["class"])))
                candidates_for_weights = []
                for weight in ("sqrt_balanced", "balanced"):
                    treatment = copy.deepcopy(best_spec)
                    treatment["class_weight"] = weight
                    if _dump(treatment) == _dump(best_spec):
                        continue
                    status, magnitude = _candidate_status(state, treatment)
                    candidates_for_weights.append((status, magnitude, weight))
                if not candidates_for_weights:
                    # The current base already uses one weighting; recommend testing
                    # its unweighted ablation as the only changed factor.
                    treatment = copy.deepcopy(best_spec)
                    treatment["class_weight"] = "none"
                    status, magnitude = _candidate_status(state, treatment)
                    candidates_for_weights.append((status, magnitude, "none"))
                status, magnitude, weight = max(candidates_for_weights,
                    key=lambda item: (*_rank(item[0], item[1]), item[2] == "sqrt_balanced"))
                facts = [f"Дисбаланс ×{float(imbalance):g}; класс {cls.get('class')} в train: {counts.get(str(cls.get('class')), counts.get(cls.get('class')))} примеров.",
                         f"На validation у класса {cls.get('class')}: support={cls.get('support')}, F1={float(cls['f1']):.3f}; средний F1 классов с поддержкой >0 равен {mean_f1:.3f}."]
                for result_status, result_magnitude, result_weight in candidates_for_weights:
                    if result_status == "fresh":
                        result = "пара ещё не проверялась"
                    elif result_status == "failed":
                        result = "запуск завершился ошибкой"
                    elif result_status == "confirmed_positive":
                        result = f"все парные фолды улучшили метрику на {result_magnitude:.6g} в среднем"
                    elif result_status == "confirmed_negative":
                        result = f"все парные фолды ухудшили метрику на {abs(result_magnitude):.6g} в среднем"
                    else:
                        result = "парные фолды дали смешанное направление"
                    facts.append(f"class_weight={result_weight}: {result} относительно текущей базы на том же fingerprint.")
                candidates.append(_hint("rare_class_weights", facts,
                    "Сравни class_weight=balanced и sqrt_balanced с исходным вариантом на тех же фолдах; проверь по каждому классу support, precision, recall и F1, а также общую метрику. Вес может поднять recall редкого класса и снизить precision.",
                    status, magnitude))

    # A shift feature must be an original input column in the profile, not a
    # generated feature or a name present only in the adversarial report.
    shift = state.get("shift") or {}
    auc = shift.get("auc")
    original = profile.get("features") or {}
    if _number(auc) and float(auc) > 0.8 and isinstance(original, dict):
        shifted = [item for item in shift.get("top_shifted_features", []) if isinstance(item, dict)
                   and item.get("feature") in original and _number(item.get("importance_share"))
                   and float(item["importance_share"]) > 0]
        by_column = {}
        for item in shifted:
            col = item["feature"]
            by_column[col] = max(float(item["importance_share"]), by_column.get(col, 0.0))
        options = []
        for col, importance in by_column.items():
            op = {"op": "drop", "cols": [col]}
            already_dropped = op in (best_spec.get("features") or [])
            treatment = _feature_op(best_spec, op)
            if treatment is None:
                treatment = copy.deepcopy(best_spec)
                treatment["features"] = list(treatment.get("features") or []) + [op]
            status, magnitude = _candidate_status(state, treatment)
            options.append((status, magnitude, col, importance, already_dropped))
        if options:
            status, magnitude, col, importance, already_dropped = max(options,
                key=lambda item: (item[0] == "fresh", *_rank(item[0], item[1]), item[3], str(item[2])))
            candidates.append(_hint("feature_shift",
                [f"Train/test adversarial AUC={float(auc):.3f}; исходный столбец {col} имеет положительную importance={importance:.3f}.",
                 "По AUC и importance направление сдвига по этому столбцу неизвестно."],
                (f"В текущей спецификации {col} уже удалён: проверь его возврат парно с текущей базой на тех же фолдах." if already_dropped else
                 f"Проверь удаление {col} парно с исходной спецификацией на тех же фолдах.") + " Направление сдвига неизвестно, а полезность столбца может сохраняться; сравни общую метрику.",
                status, magnitude))

    candidates.sort(key=lambda h: (-h["_rank"][0], -h["_rank"][1], _ORDER.index(h["id"])))
    return [{key: hint[key] for key in ("id", "facts", "text")} for hint in candidates[:2]]
