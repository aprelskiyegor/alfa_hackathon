"""Independent evaluation, target semantics and validation objective regressions."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from ruzik_agent.data import load_task, write_submission
from ruzik_agent.decisions import tune_decision
from ruzik_agent.evaluation import evaluate, validation_summary
from ruzik_agent.models import PreparedModel
from scripts.benchmark_suite import cases, materialize, score_csv, outer_split, local_cases
from scripts.compare_benchmarks import compare
from test_project import fixture


class GeneralizationContracts(unittest.TestCase):
    def test_positive_class_first_explicit_and_task_and_probability_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = fixture(tmp)
            path.write_text('# Task\n## Метрика\nf1\npositive_class: negative\n')
            task, train, test, _ = load_task(path)
            self.assertEqual(task.context()['positive_class'], 'negative')
            self.assertEqual(task.context()['positive_class_source'], 'task')
            truth = ['negative', 'negative', 'positive']
            metrics, _ = evaluate(task.context(), truth, ['negative', 'positive', 'positive'])
            self.assertAlmostEqual(metrics['f1'], 2/3)
            explicit = load_task(path, positive_class='positive')[0]
            self.assertEqual(explicit.context()['positive_class'], 'positive')
            with self.assertRaises(ValueError):
                load_task(path, positive_class='absent')
            from ruzik_agent.worker import prediction
            context = {**task.context(), 'metric': 'roc_auc'}
            model = PreparedModel({'family': 'linear', 'decision': 'macro_calibrated'}, context, 42, 1).fit(train[task.features], train[task.target])
            self.assertIsNone(model.calibration_)
            np.testing.assert_allclose(prediction(model, test[task.features], context), model.predict_proba(test[task.features])[:, 0])

    def test_exact_binary_f1_threshold_including_ties_matches_brute_force(self):
        rng = np.random.default_rng(5)
        context = {'metric': 'f1', 'positive_class': 'alert', 'classes': ['alert', 'normal']}
        for _ in range(12):
            scores = np.round(rng.uniform(size=80), 1)
            truth = np.where(rng.random(80)<.15, 'alert', 'normal')
            _, threshold, info = tune_decision(context, truth, np.column_stack([scores, 1-scores]), context['classes'])
            best = max(f1_score(truth, np.where(scores>=t, 'alert', 'normal'), pos_label='alert')
                       for t in np.r_[np.unique(scores), 1.1])
            self.assertAlmostEqual(info['tuned_score'], best)
            self.assertEqual(info['metric'], 'f1')
            if threshold is not None:
                self.assertAlmostEqual(f1_score(truth, np.where(scores>=threshold, 'alert', 'normal'), pos_label='alert'), best)

    def test_pooled_mean_primary_and_repeated_records_are_distinct(self):
        context = {'task_type': 'regression', 'metric': 'rmse'}
        truths = [np.array([0., 1.]), np.array([2., 3., 4., 5.])]
        predictions = [truths[0]+10, truths[1]+1]
        indices = [np.array([0, 1]), np.array([1, 2, 3, 4])]
        selected, summary = validation_summary(context, truths, predictions, indices)
        self.assertAlmostEqual(selected['rmse'], 5.5)
        self.assertAlmostEqual(summary['pooled']['rmse'], np.sqrt(34))
        self.assertEqual(summary['primary']['rmse'], 10)
        self.assertEqual(summary['repeated_validation_records'], 1)
        self.assertEqual(validation_summary(context, truths, predictions, indices, 'primary')[0]['rmse'], 10)

    def test_external_evaluator_uses_final_csv_and_rejects_reordered_ids(self):
        case = next(c for c in cases() if c['name']=='iris')
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)/'inputs'
            truth, meta = materialize(case, folder, 42)
            task, train, test, _ = load_task(folder/'task.md')
            self.assertNotIn('response', test)
            self.assertEqual(set(p.name for p in folder.iterdir()),
                             {'train.csv', 'test.csv', 'data_dictionary.csv', 'sample_submission.csv', 'task.md'})
            output = Path(tmp)/'submission.csv'
            write_submission(task, test, truth, output)
            self.assertEqual(score_csv(folder, output, truth)[0]['macro_f1'], 1)
            pd.read_csv(output).iloc[::-1].to_csv(output, index=False)
            with self.assertRaises(ValueError):
                score_csv(folder, output, truth)
            self.assertFalse(set(meta['train_indices']) & set(meta['test_indices']))

    def test_outer_time_and_group_splits_respect_structure(self):
        for case in [c for c in cases() if c['name'] in {'temporal_entities', 'grouped_entities'}]:
            a, b, split = outer_split(case, 42)
            if split == 'time':
                self.assertLess(case['X'].iloc[a].observation_period.max(), case['X'].iloc[b].observation_period.min())
            else:
                self.assertFalse(set(case['X'].iloc[a].entity) & set(case['X'].iloc[b].entity))

    def test_benchmark_comparison_refuses_changed_outer_split(self):
        import json
        from ruzik_agent.io import write_json
        with tempfile.TemporaryDirectory() as tmp:
            roots = [Path(tmp)/name for name in ['old', 'new']]
            for root in roots:
                write_json(root/'benchmark_config.json', {'time_budget': 35, 'threads': 1, 'max_trials': 4})
                write_json(root/'iris'/'42'/'manifest.json', {'input_hashes': {'train.csv': 'same'},
                            'train_indices': [0, 1], 'test_indices': [2, 3]})
                write_json(root/'summary.json', [{'variant': 'agent', 'name': 'iris', 'seed': 42,
                           'metric': 'macro_f1', 'returncode': 0, 'final_fit': 'ok', 'valid_submission': True,
                           'external_score': .9}])
            self.assertEqual(compare(*roots, baseline_variant='agent')['dataset_weighted_win_credit'], .5)
            path = roots[1]/'iris'/'42'/'manifest.json'
            value = json.loads(path.read_text())
            value['test_indices'] = [3, 2]
            write_json(path, value)
            with self.assertRaises(ValueError):
                compare(*roots, baseline_variant='agent')

    def test_local_manifest_pin_and_explicit_target_derived_column_exclusion(self):
        import json
        import hashlib
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pd.DataFrame({'feature': [1, 2], 'target': [0, 1], 'target_copy': [0, 1]}).to_csv(root/'data.csv', index=False)
            spec = [{'name': 'local', 'path': 'data.csv', 'target': 'target', 'metric': 'f1',
                     'drop_columns': ['target_copy'], 'sha256': hashlib.sha256((root/'data.csv').read_bytes()).hexdigest()}]
            (root/'manifest.json').write_text(json.dumps(spec))
            self.assertEqual(list(local_cases(root/'manifest.json')[0]['X']), ['feature'])
            (root/'data.csv').write_text('different content')
            with self.assertRaises(ValueError):
                local_cases(root/'manifest.json')


if __name__ == '__main__':
    unittest.main()
