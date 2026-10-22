"""Leakage and scheduling checks independent of any public feature names."""
import tempfile
import unittest
import time
from pathlib import Path

import numpy as np
import pandas as pd

from ruzik_agent.data import load_task
from ruzik_agent.features import FeatureOperations
from ruzik_agent.validation import validation_plan, inner_split
from ruzik_agent.schemas import normalize
from ruzik_agent.llm import PendingResearch
from ruzik_agent.models import PreparedModel, validate_candidate
from ruzik_agent.runtime import run_worker, PrunedTrial
from test_project import fixture


class ResearchContracts(unittest.TestCase):
    def test_auto_temporal_plan_and_inner_split(self):
        with tempfile.TemporaryDirectory() as tmp:
            task, train, test, _ = load_task(fixture(tmp, False))
            train['observation_period'] = np.repeat([1, 2, 3, 4, 5, 6], 30)
            test['observation_period'] = 7
            task.features.append('observation_period')
            folds, manifest = validation_plan(task, train, test, 42, 'auto', None, None, 2)
            self.assertEqual(manifest['time_column'], 'observation_period')
            self.assertEqual(len(folds), 2)
            for a, b in folds:
                self.assertLess(train.observation_period.iloc[a].max(), train.observation_period.iloc[b].min())
                X, y = train[task.features].iloc[a], train.answer.iloc[a]
                ia, ib = inner_split(X, y, {**task.context(), 'time_column': 'observation_period'}, 42)
                self.assertLess(X.observation_period.iloc[ia].max(), X.observation_period.iloc[ib].min())
            # Explicit IID choice is respected.
            _, random = validation_plan(task, train, test, 42, 'random', None, None, 1)
            self.assertIsNone(random['time_column'])

    def test_dense_timestamps_use_windows_and_grouped_inner_has_no_overlap(self):
        with tempfile.TemporaryDirectory() as tmp:
            task, train, test, _ = load_task(fixture(tmp, False))
            train['event_timestamp'] = pd.date_range('2020-01-01', periods=len(train)).astype(str)
            test['event_timestamp'] = pd.date_range('2022-01-01', periods=len(test)).astype(str)
            task.features.append('event_timestamp')
            task.categories.append('event_timestamp')
            folds, _ = validation_plan(task, train, test, 42, 'auto', None, None, 2)
            self.assertTrue(all(len(b)>20 for a, b in folds))
            self.assertLess(train.event_timestamp.iloc[folds[0][0]].max(), train.event_timestamp.iloc[folds[0][1]].min())
        X = pd.DataFrame({'signal': np.tile(np.arange(30), 4)})
        y = pd.Series(np.tile(np.arange(30)%2, 4))
        a, b = inner_split(X, y, {'task_type': 'classification'}, 42)
        self.assertFalse(set(X.signal.iloc[a]) & set(X.signal.iloc[b]))

    def test_lag_and_encoding_never_see_current_or_future_targets(self):
        X = pd.DataFrame({'entity': ['a', 'b']*4, 'period': np.repeat([1, 2, 3, 4], 2)})
        y = pd.Series([10., 20., 30., 40., 50., 60., 70., 80.])
        operations = [{'op': kind, 'cols': ['entity'], 'smoothing': 1.} for kind in ['target_encode', 'target_lag']]
        context = {'task_type': 'regression', 'time_column': 'period'}
        first = FeatureOperations(operations, context, 42)
        a = first.fit_transform(X, y)
        changed = y.copy()
        changed.iloc[4:] = 999999.
        b = FeatureOperations(operations, context, 42).fit_transform(X, changed)
        np.testing.assert_allclose(a.iloc[:6, -2:], b.iloc[:6, -2:], equal_nan=True)
        self.assertTrue(a.iloc[:2, -2:].isna().all().all())
        self.assertEqual(a.loc[4, 'op_1_target_lag'], 30.)
        # Validation predictions are computed from training history only.
        query = pd.DataFrame({'entity': ['a', 'new'], 'period': [5, 5]})
        values = first.transform(query)
        self.assertEqual(values.loc[0, 'op_1_target_lag'], 70.)
        self.assertTrue(pd.isna(values.loc[1, 'op_1_target_lag']))
        second = FeatureOperations([{'op': 'target_lag', 'cols': ['entity'], 'smoothing': 1., 'lag': 2}], context, 42)
        encoded = second.fit_transform(X, y)
        self.assertEqual(encoded.loc[4, 'op_0_target_lag'], 10.)

    def test_crossfit_encoding_has_no_self_target(self):
        X = pd.DataFrame({'key': [f'k{i}' for i in range(50)]})
        y = pd.Series(np.arange(50, dtype=float))
        operation = [{'op': 'target_encode', 'cols': ['key'], 'smoothing': 20.}]
        a = FeatureOperations(operation, {'task_type': 'regression'}, 42).fit_transform(X, y)
        changed = y.copy()
        changed.iloc[0] = 100000.
        b = FeatureOperations(operation, {'task_type': 'regression'}, 42).fit_transform(X, changed)
        self.assertEqual(a.loc[0, 'op_0_target_encode'], b.loc[0, 'op_0_target_encode'])

    def test_grouped_target_encoding_excludes_entire_group(self):
        X = pd.DataFrame({'group': np.repeat(np.arange(10), 5), 'value': np.arange(50)})
        y = pd.Series(np.arange(50, dtype=float))
        operation = [{'op': 'target_encode', 'cols': ['group'], 'smoothing': 20.}]
        context = {'task_type': 'regression', 'group_column': 'group'}
        a = FeatureOperations(operation, context, 42).fit_transform(X, y)
        y.iloc[:5] = 100000.
        b = FeatureOperations(operation, context, 42).fit_transform(X, y)
        np.testing.assert_allclose(a.iloc[:5, -1], b.iloc[:5, -1])

    def test_cache_does_not_reuse_another_fold_or_target(self):
        with tempfile.TemporaryDirectory() as tmp:
            X = pd.DataFrame({'x': np.arange(60, dtype=float), 'category': ['a', 'b']*30})
            context = {'task_type': 'regression', 'categories': ['category'], 'cache_dir': tmp}
            candidate = {'family': 'extra_trees', 'params': {'n_estimators': 20},
                         'operations': [{'op': 'target_encode', 'cols': ['category']}]}
            a = PreparedModel(candidate, context, 42, 1).fit(X, X.x)
            b = PreparedModel(candidate, context, 42, 1).fit(X, -X.x)
            self.assertGreater(a.predict(X).mean(), 0)
            self.assertLess(b.predict(X).mean(), 0)
            c = PreparedModel(candidate, context, 42, 1).fit(X.iloc[:30], X.x.iloc[:30])
            self.assertLess(c.operations.global_, a.operations.global_)

    def test_schema_extension_and_unknown_operation(self):
        base = normalize({'family': 'lightgbm', 'operations': [{'op': 'missing_flags', 'cols': ['x']}]})
        result = normalize({'extends_best': True, 'params': {'num_leaves': 15},
                            'operations': [{'op': 'missing_flags', 'cols': ['x']}]}, base)
        self.assertEqual(len(result['operations']), 1)
        self.assertEqual(result['params']['num_leaves'], 15)
        with self.assertRaises(ValueError):
            normalize({'family': 'lightgbm', 'operations': [{'op': 'invented', 'cols': ['x']}]})
        for params in [{'n_estimators': 20.5}, {'max_depth': 'wrong'}, {'colsample_bytree': 3}]:
            with self.assertRaises(ValueError):
                validate_candidate({'family': 'lightgbm', 'params': params})

    def test_pruning_stops_and_reaps_worker(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            np.save(root/'fold_0.npy', np.array([1.]), allow_pickle=False)
            with self.assertRaises(PrunedTrial):
                run_worker(root, {'bundle': str(root/'absent'), 'threads': 1}, 10, 24000, prune=lambda values: True)
            import json
            result = json.loads((root/'process.json').read_text())
            self.assertIn('Ранний отсев', result['stop_reason'])

    def test_slow_planner_is_nonblocking_and_snapshot_is_immutable(self):
        class Researcher:
            closed = False
            def propose(self, snapshot):
                time.sleep(.15)
                return snapshot
            def close(self):
                self.closed = True
        researcher = Researcher()
        pending = PendingResearch(researcher)
        snapshot = {'score': [1.]}
        tick = time.monotonic()
        pending.submit(snapshot)
        snapshot['score'][0] = 999.
        self.assertLess(time.monotonic()-tick, .1)
        self.assertFalse(pending.ready())
        deadline = time.monotonic()+2
        while not pending.ready() and time.monotonic()<deadline:
            time.sleep(.01)
        self.assertEqual(pending.receive()['score'], [1.])
        pending.close()
        self.assertTrue(researcher.closed)


if __name__ == '__main__':
    unittest.main()
