"""Deterministic, metric-driven local search; no public feature names."""
from copy import deepcopy
from itertools import combinations
import json

import numpy as np
import pandas as pd

from .schemas import configuration


def digest(candidate):
    return json.dumps(configuration(candidate), sort_keys=True)


def entity_candidates(X, test, time_column):
    if not time_column:
        return []
    # Candidate keys only: repeatability across periods is not proof of identity.
    columns = [c for c in X if c != time_column and 20 <= X[c].nunique() <= .9*len(X)]
    columns = sorted(columns, key=lambda c: -X[c].nunique())[:7]
    cats = [c for c in X if c != time_column and 2 <= X[c].nunique() < 100]
    groups = [[c] for c in columns]
    groups += [list(key) for key in combinations(columns[:5], 2)]
    groups += [[c, d] for c in columns[:3] for d in cats[:4] if c != d]
    groups += [list(dict.fromkeys([a, b, c])) for a, b in combinations(columns[:5], 2) for c in cats[:4]
               if len({a, b, c}) == 3]
    scored = []
    for cols in groups:
        k = pd.util.hash_pandas_object(X[cols], index=False)
        periods = pd.DataFrame({'key': k, 'period': X[time_column]}).groupby('key').period.nunique()
        recurring = periods[periods >= 2].index
        train_coverage = float(k.isin(recurring).mean())
        test_coverage = float(pd.util.hash_pandas_object(test[cols], index=False).isin(recurring).mean())
        if train_coverage > .2 and test_coverage > .2 and len(periods) > 30:
            # Prefer specific recurring keys over broad segments.
            collisions = pd.DataFrame({'key': k, 'period': X[time_column]}).duplicated().mean()
            scored.append({'cols': cols, 'coverage': round(test_coverage, 3),
                           'same_period_collision_fraction': round(float(collisions), 4),
                           'rank': train_coverage*np.log1p(len(periods))/(1+10*collisions)})
    return sorted(scored, key=lambda x: -x['rank'])[:2]


def initial_candidates(task_type):
    return [{'family': f, 'params': {}, 'hypothesis': 'Сравнение качества и скорости семейства '+f}
            for f in ['lightgbm', 'extra_trees', 'catboost']]


def strong_candidates(task, profile):
    simple = [{'family': 'linear', 'hypothesis': 'Линейная модель проверит простую структуру данных'}] if profile['train_shape'][0] <= 5000 and not profile.get('time_column') else []
    if task.task_type == 'regression':
        ops = []
        keys = profile.get('entity_candidates', [])
        if keys:
            ops = [{'op': 'target_encode', 'cols': keys[0]['cols']},
                   {'op': 'target_lag', 'cols': keys[0]['cols']}]
        result = [{'family': 'lightgbm', 'operations': ops, 'hypothesis': 'История повторяющегося ключа улучшит перенос во времени'}] if ops else []
        if profile['target_quantiles']['0.0'] >= 0:
            result += [{'family': 'lightgbm', 'operations': ops, 'target_transform': t,
                        'hypothesis': 'Проверка шкалы таргета '+t+' на исходной метрике'} for t in ['log1p', 'sqrt']]
        if ops:
            result += [{'family': 'catboost', 'operations': ops, 'hypothesis': 'Нативные категории и история сущности'},
                       {'family': 'lightgbm', 'operations': ops, 'offset': 'lag', 'hypothesis': 'Предсказывать отклонение от прошлого значения'}]
            for other in keys[1:]:
                result.append({'family': 'lightgbm', 'operations': [{'op': kind, 'cols': other['cols']} for kind in ['target_encode', 'target_lag']],
                               'hypothesis': 'Проверка альтернативного ключа сущности'})
            result.append({'family': 'lightgbm', 'operations': ops+[{'op': 'target_lag', 'cols': keys[0]['cols'], 'lag': 2}],
                           'hypothesis': 'Дополнительное предыдущее наблюдение сущности'})
        if profile['target_quantiles']['0.0'] > 0:
            result.append({'family': 'lightgbm', 'target_transform': 'gamma', 'operations': ops,
                           'hypothesis': 'Gamma для положительного таргета — проверяемая альтернатива'})
        return simple + result
    calibration = [{'family': 'extra_trees', 'decision': 'macro_calibrated', 'hypothesis': 'Поправки решений ExtraTrees по внутренней calibration'}] if task.metric in {'macro_f1', 'f1'} else []
    return simple + calibration + [{'family': 'lightgbm', 'params': {'class_weight': weight, 'num_leaves': leaves},
             'hypothesis': 'Веса классов и сложность дерева для '+task.metric}
            for weight, leaves in [('balanced', 31), (None, 63)]] + [
            {'family': 'extra_trees', 'params': {'class_weight': 'balanced'}, 'hypothesis': 'Балансировка ExtraTrees'},
            *([{'family': 'lightgbm', 'decision': 'macro_calibrated', 'hypothesis': 'Внутренняя настройка решений для целевой метрики'}] if task.metric in {'f1', 'macro_f1', 'weighted_f1', 'accuracy'} else []),
            {'family': 'catboost', 'params': {'auto_class_weights': 'SqrtBalanced'}, 'hypothesis': 'CatBoost с умеренной балансировкой'}]


def tuning_candidate(best, history, seed, counter, task_type='regression'):
    rng = np.random.default_rng(seed+counter*7919)
    successful = [h['candidate'] for h in history if h.get('status') == 'ok']
    # Explore other model families as well as the current leader.
    base = best['candidate'] if best and (counter % 4 or not successful) else successful[counter % len(successful)] if successful else initial_candidates('regression')[0]
    candidate = deepcopy(configuration(base))
    grids = {
        'lightgbm': {'num_leaves': [15, 31, 63, 127], 'min_child_samples': [10, 20, 50, 100],
                     'reg_lambda': [.1, 2, 10, 30], 'learning_rate': [.02, .04, .08], 'colsample_bytree': [.6, .8, 1.]},
        'catboost': {'depth': [4, 6, 8], 'learning_rate': [.025, .05, .08], 'l2_leaf_reg': [1, 5, 15, 40], 'random_strength': [.1, 1, 3]},
        'extra_trees': {'min_samples_leaf': [1, 2, 4, 8], 'max_features': [.5, .8, 1.], 'n_estimators': [160, 260, 400]},
        'linear': {'C' if task_type == 'classification' else 'alpha': [.1, 1., 10., 100.]},
    }
    choices = grids[candidate['family']]
    key = list(choices)[int(rng.integers(len(choices)))]
    candidate['params'][key] = choices[key][int(rng.integers(len(choices[key])))]
    candidate['hypothesis'] = 'Адаптивный поиск: '+key+'='+str(candidate['params'][key])
    return candidate
