"""Sequential supervisor with deadlines, process cleanup and independent scoring."""
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import joblib
import numpy as np
import psutil
from sklearn.dummy import DummyClassifier, DummyRegressor

from . import __version__
from .data import load_task, profile, make_split, write_submission, MAXIMIZE, PROBABILITY_METRICS
from .evaluation import evaluate
from .io import Journal, write_json
from .models import validate_candidate
from .report import render_report


def stop_process(process):
    if process.poll() is None:
        if os.name == "posix":
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        else:
            process.kill()
    process.wait()


class PrunedTrial(RuntimeError):
    pass


def run_worker(root, request, timeout, memory_mb, prune=None):
    write_json(root / "request.json", request)
    package_root = str(Path(__file__).resolve().parent.parent if __package__ else Path(__file__).resolve().parent)
    worker_module = f"{__package__}.worker" if __package__ else "ruzik_worker"
    # Drop secrets/proxy settings; numerical libraries receive explicit thread limits.
    env = {"PATH": os.defpath, "PYTHONPATH": package_root, "PYTHONIOENCODING": "utf-8",
           **{name: str(request["threads"]) for name in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"]}}
    started = time.monotonic()
    with (root / "stdout.log").open("w") as out, (root / "stderr.log").open("w") as err:
        process = subprocess.Popen([sys.executable, "-m", worker_module, str(root / "request.json")],
                                   cwd=root, stdout=out, stderr=err, env=env, start_new_session=os.name == "posix")
        reason = None
        peak = 0
        checked = False
        try:
            while process.poll() is None:
                first_fold = root / 'fold_0.npy'
                if prune and not checked and first_fold.exists():
                    checked = True
                    if prune(np.load(first_fold, allow_pickle=False)):
                        reason = 'Ранний отсев: существенное ухудшение на основном фолде'
                        break
                if time.monotonic() - started > timeout:
                    reason = "Превышен лимит времени процесса"
                    break
                try:
                    parent = psutil.Process(process.pid)
                    rss = psutil.Process().memory_info().rss + sum(p.memory_info().rss for p in [parent] + parent.children(recursive=True) if p.is_running())
                    peak = max(peak, rss)
                    if rss > memory_mb*1024**2:
                        reason = "Превышен общий лимит RSS supervisor и worker"
                        break
                except psutil.Error:
                    pass
                time.sleep(.15)
        finally:
            stop_process(process)
        write_json(root / "process.json", {"returncode": process.returncode, "peak_rss_mb": round(peak/1024**2, 2),
                                           "seconds": time.monotonic()-started, "stop_reason": reason,
                                           "memory_scope": "supervisor_and_worker_tree"})
    if reason or process.returncode:
        if reason and reason.startswith('Ранний отсев'):
            raise PrunedTrial(reason)
        tail = (root / "stderr.log").read_text(errors="replace")[-4000:]
        raise RuntimeError(reason or tail or f"worker exit {process.returncode}")
    return json.loads((root / "result.json").read_text())


from .search import initial_candidates


def run(config):
    from .validation import validation_plan
    from .search import entity_candidates, strong_candidates, tuning_candidate, digest
    from .schemas import normalize, configuration
    from .llm import PendingResearch
    started = getattr(config, 'process_started', None) or time.monotonic()
    deadline = started + config.time_budget
    task, train, test, _ = load_task(config.task, config.target, config.task_type, config.metric, getattr(config, 'positive_class', None))
    root = Path(config.run_dir).resolve() if config.run_dir else task.path.parent / 'runs' / (time.strftime('%Y%m%d-%H%M%S')+'-'+str(os.getpid()))
    if root.exists() and any(root.iterdir()):
        raise ValueError('Каталог запуска уже используется')
    journal = Journal(root)
    output = Path(config.output).resolve() if config.output else task.path.parent / 'submission.csv'
    context = task.context()
    # Write the emergency CSV before profiling, hashing or planning.
    probabilistic = task.metric in PROBABILITY_METRICS
    dummy = DummyClassifier(strategy='prior' if probabilistic else 'most_frequent') if task.task_type == 'classification' else DummyRegressor(strategy='mean')
    dummy.fit(train[task.features], train[task.target])
    def dummy_predict(frame):
        return dummy.predict_proba(frame)[:, list(dummy.classes_).index(context['positive_class'])] if probabilistic else dummy.predict(frame)
    write_submission(task, test, dummy_predict(test[task.features]), output)
    journal.event('fallback', 'Ранний резервный CSV сохранён', output=str(output))
    folds, split = validation_plan(task, train, test, config.seed, config.split, config.group_column, config.time_column, config.folds)
    context.update(time_column=split['time_column'], group_column=split['group_column'])
    data_profile = profile(task, train, test)
    data_profile['time_column'] = split['time_column']
    data_profile['entity_candidates'] = entity_candidates(train[task.features], test[task.features], split['time_column'])
    data_profile['validation'] = split
    fingerprint = hashlib.sha256()
    for name, file in sorted(task.files.items()):
        fingerprint.update(name.encode())
        with open(file, 'rb') as stream:
            for chunk in iter(lambda: stream.read(1024*1024), b''):
                fingerprint.update(chunk)
    split['input_fingerprint'] = fingerprint.hexdigest()
    write_json(root / 'task.json', context)
    write_json(root / 'profile.json', data_profile)
    write_json(root / 'split.json', split)
    np.savez(root / 'split.npz', train_indices=folds[0][0], validation_indices=folds[0][1],
             **{f'{kind}_{i}': ix for i, fold in enumerate(folds) for kind, ix in zip(['train', 'validation'], fold)})
    bundle_path = root / 'data.joblib'
    context['cache_dir'] = str(root / 'cache')
    joblib.dump({'X': train[task.features], 'y': train[task.target], 'test': test[task.features],
                 'context': context, 'folds': folds}, bundle_path)

    def score_predictions(predictions):
        metrics_by_fold, offset = [], 0
        diagnostics = None
        for a, b in folds:
            metrics, diagnostic = evaluate(context, train[task.target].iloc[b], predictions[offset:offset+len(b)])
            metrics_by_fold.append(metrics)
            if diagnostics is None:
                diagnostics = diagnostic  # Latest/primary fold, not overlapping rows pooled together.
                if task.task_type == 'regression':
                    from .evaluation import regression_segments
                    diagnostics.update(regression_segments(train.iloc[b], task.target, predictions[offset:offset+len(b)], task.categories, split['time_column']))
                    if data_profile['entity_candidates']:
                        cols = data_profile['entity_candidates'][0]['cols']
                        import pandas as pd
                        known = pd.util.hash_pandas_object(train.iloc[b][cols], index=False).isin(
                            pd.util.hash_pandas_object(train.iloc[a][cols], index=False)).to_numpy()
                        errors = train[task.target].iloc[b].to_numpy()-predictions[offset:offset+len(b)]
                        diagnostics['entity_segments'] = {name: {'rows': int(mask.sum()), 'rmse': float(np.sqrt(np.mean(errors[mask]**2)))}
                            for name, mask in [('known_key', known), ('new_key', ~known)] if mask.any()}
            offset += len(b)
        if len(predictions) != offset:
            raise ValueError('Число OOF-прогнозов не совпадает с планом')
        from .evaluation import validation_summary
        boundaries = np.cumsum([0]+[len(b) for _, b in folds])
        selected, summary = validation_summary(context, [train[task.target].iloc[b].to_numpy() for _, b in folds],
            [predictions[boundaries[i]:boundaries[i+1]] for i in range(len(folds))],
            [b for _, b in folds], getattr(config, 'selection_score', 'fold_mean'))
        diagnostics['validation_summary'] = summary
        return selected, diagnostics, [m[task.metric] for m in metrics_by_fold]

    fallback = []
    for a, b in folds:
        dummy.fit(train[task.features].iloc[a], train[task.target].iloc[a])
        fallback.append(dummy_predict(train[task.features].iloc[b]))
    fallback_metrics, _, _ = score_predictions(np.concatenate(fallback))
    history, best, seen = [], None, set()
    reserve = max(10, .2*config.time_budget)
    researcher = pending = None
    llm_error, llm_failures, llm_finished, successful_llm = None, 0, False, 0
    if not config.offline:
        try:
            from .llm import Researcher
            researcher = Researcher(config.max_tokens, config.llm_timeout)
            pending = PendingResearch(researcher)
        except Exception as error:
            llm_error = str(error)
            journal.event('llm_unavailable', llm_error)
    packages = data_profile['available_packages']
    def installed(candidate):
        return packages.get({'linear': 'scikit-learn', 'extra_trees': 'scikit-learn'}.get(candidate['family'], candidate['family'])) is not None
    queue = [('baseline', c) for c in initial_candidates(task.task_type) if installed(c)][:config.initial_trials]
    local_queue = [('host', c) for c in strong_candidates(task, data_profile) if installed(c)]
    tuning_index = 0
    stop_reason = 'Лимит экспериментов'
    try:
        while len(history) < config.max_trials:
            remaining = deadline-time.monotonic()
            if remaining < reserve+3:
                stop_reason = 'Резерв финального обучения'
                break
            artifact_bytes = sum(p.stat().st_size for p in root.rglob('*') if p.is_file())
            if artifact_bytes > config.artifact_mb*1024**2:
                stop_reason = 'Лимит артефактов; сохранён лучший результат'
                break
            if pending and pending.ready():
                try:
                    proposal = pending.receive()
                    journal.event('llm_proposal', proposal.get('hypothesis', proposal.get('reason', 'Ответ')), proposal=proposal)
                    if proposal['action'] == 'finish':
                        llm_finished = True
                    else:
                        queue.insert(0, ('llm', {k: v for k, v in proposal.items() if k != 'action'}))
                    llm_failures = 0
                except Exception as error:
                    llm_error = f'{type(error).__name__}: {error}'[-2500:]
                    llm_failures += 1
                    journal.event('llm_error', llm_error)
            if (pending and pending.future is None and not llm_finished and llm_failures < 3 and best
                    and not any(source == 'llm' for source, _ in queue)):
                # immutable snapshot; proposal can arrive after several local trials
                pending.submit(task, data_profile, history, remaining, min(config.llm_timeout, max(1, remaining-reserve-2)))
            if queue:
                source, candidate = queue.pop(0)
            elif local_queue:
                source, candidate = local_queue.pop(0)
            else:
                source = 'tuning'
                tuning_index += 1
                candidate = tuning_candidate(best, history, config.seed, tuning_index, task.task_type)
                if tuning_index > max(300, config.max_trials*30):
                    stop_reason = 'Пространство конфигураций исчерпано'
                    break
            try:
                candidate = normalize(candidate)
                validate_candidate(candidate)
                key = digest(candidate)
                if key in seen:
                    continue
                seen.add(key)
            except ValueError as error:
                journal.event('invalid_proposal', str(error), source=source)
                if researcher and source == 'llm':
                    researcher.feedback = str(error)
                continue
            candidate_reserve = reserve
            peers = [h for h in history if h.get('status') == 'ok' and h['candidate']['family'] == candidate['family']]
            if peers:
                comparable = [h for h in peers if h['candidate']['decision'] == candidate['decision']]
                base_fit = max(h.get('max_fold_fit_seconds', h['train_seconds']/len(folds)) for h in (comparable or peers))
                if not comparable and candidate['decision'] == 'macro_calibrated':
                    base_fit *= 2.5
                candidate_reserve = max(reserve, base_fit*len(train)/min(len(a) for a, _ in folds)*1.6+8)
            if deadline-time.monotonic() < candidate_reserve+3:
                journal.event('deferred', 'Для этой конфигурации не остаётся резерва refit', candidate=candidate)
                continue
            trial_root = root / f'trial_{len(history)+1:03d}'
            trial_root.mkdir()
            tick = time.monotonic()
            result = {'id': trial_root.name, 'source': source, 'hypothesis': candidate['hypothesis'],
                      'rationale': candidate['rationale'], 'candidate': candidate, 'status': 'error', 'accepted': False}
            journal.event('hypothesis', candidate['hypothesis'], trial=result['id'])
            try:
                request = {'bundle': str(bundle_path), 'candidate': configuration(candidate), 'mode': 'trial', 'seed': config.seed, 'threads': config.threads}
                def prune(values):
                    primary = evaluate(context, train[task.target].iloc[folds[0][1]], values)[0][task.metric]
                    reference = best['fold_scores'][0]
                    margin = config.prune_margin*max(abs(reference), 1e-3)
                    return primary < reference-margin if task.metric in MAXIMIZE else primary > reference+margin
                worker = run_worker(trial_root, request, max(.1, min(config.trial_timeout, deadline-time.monotonic()-candidate_reserve)), config.memory_mb,
                                    prune=prune if best and source == 'tuning' and len(folds)>1 and config.prune_margin else None)
                prediction = np.load(trial_root / 'validation.npy', allow_pickle=False)
                metrics, diagnostics, fold_scores = score_predictions(prediction)
                score = metrics[task.metric]
                reference = best['score'] if best else fallback_metrics[task.metric]
                accepted = score > reference+1e-8 if task.metric in MAXIMIZE else score < reference-1e-8
                result.update(status='ok', score=score, metrics=metrics, fold_scores=fold_scores, diagnostic=diagnostics,
                              accepted=accepted, train_seconds=worker['train_seconds'], importance=worker['importance'],
                              max_fold_fit_seconds=worker['max_fold_fit_seconds'],
                              best_iterations=worker['best_iterations'], inner_strategy=worker['inner_strategy'],
                              calibration=worker.get('calibration'), early_stopping_error=worker.get('early_stopping_error'))
                write_json(trial_root / 'evaluation.json', {'metrics': metrics, 'diagnostic': diagnostics, 'fold_scores': fold_scores})
                if source == 'llm':
                    successful_llm += 1
                if accepted:
                    write_submission(task, test, np.load(trial_root / 'test.npy', allow_pickle=False), output)
                    best = result
                    reserve = max(10, worker['max_fold_fit_seconds']*len(train)/min(len(a) for a, _ in folds)*1.5+5)
                journal.event('measurement', f'{task.metric}={score:.6f}', trial=result['id'], accepted=accepted, fold_scores=fold_scores)
            except Exception as error:
                if isinstance(error, PrunedTrial):
                    result['status'] = 'pruned'
                result['error'] = f'{type(error).__name__}: {error}'[-3500:]
                journal.event('trial_error', result['error'], trial=result['id'])
            result['seconds'] = time.monotonic()-tick
            history.append(result)
            write_json(trial_root / 'summary.json', result)
            write_json(root / 'experiments.json', history)
            if best:
                write_json(root / 'best.json', best)
            # Keep only the best emergency model; OOF arrays stay for ensembling.
            for old in root.glob('trial_*/model.joblib'):
                if best and old.parent.name != best['id']:
                    old.unlink(missing_ok=True)
    finally:
        if pending:
            pending.close()
    members = [(best, 1.)] if best else []
    ensemble = {'status': 'disabled_or_inapplicable'}
    if best and config.ensemble and task.task_type == 'regression' and len(folds) >= 2:
        ensemble, proposed = select_ensemble(root, history, best, folds, score_predictions, task.metric, task.metric in MAXIMIZE)
        # Refit ensemble only with enough time for every member; otherwise leader wins.
        estimate = sum(h.get('train_seconds', 0)*len(train)/min(len(a) for a, _ in folds) for h, _ in proposed)*1.3+5
        if ensemble['status'] == 'accepted' and deadline-time.monotonic() > estimate:
            members = proposed
        elif ensemble['status'] == 'accepted':
            ensemble['status'] = 'insufficient_refit_time'
    final = {'status': 'skipped', 'reason': 'Нет модели лучше резервного прогноза'}
    if members and deadline-time.monotonic() > 3:
        try:
            from .ensemble import AveragedModels
            models, weights, final_prediction = [], [], None
            final_root = root / 'final'
            final_root.mkdir()
            for i, (winner, weight) in enumerate(members):
                member_root = final_root / f'member_{i}'
                member_root.mkdir()
                iterations = [v for v in winner.get('best_iterations', []) if v]
                request = {'bundle': str(bundle_path), 'candidate': configuration(winner['candidate']), 'mode': 'final',
                           'seed': config.seed, 'threads': config.threads,
                           'fixed_iterations': int(np.median(iterations)) if iterations else None}
                worker = run_worker(member_root, request, max(.1, deadline-time.monotonic()-2), config.memory_mb)
                models.append(joblib.load(member_root / 'model.joblib'))
                weights.append(weight)
                values = np.load(member_root / 'test.npy', allow_pickle=False)
                # Save the leader immediately, even if a later ensemble refit fails.
                if i == 0:
                    write_submission(task, test, values, output)
                if len(members) == 1:
                    final_prediction = values
                else:
                    final_prediction = weight*values if final_prediction is None else final_prediction+weight*values
            model = models[0] if len(models) == 1 else AveragedModels(models, weights, context)
            joblib.dump(model, final_root / 'model.joblib')
            write_submission(task, test, final_prediction, output)
            final = {'status': 'ok', 'model': str(final_root / 'model.joblib'), 'members': [h['id'] for h, _ in members],
                     'seconds': time.monotonic()-started}
        except Exception as error:
            final = {'status': 'failed', 'reason': str(error)[-2500:], 'fallback': 'Сохранён последний валидный CSV'}
            journal.event('final_fit_error', final['reason'])
    status = 'offline' if config.offline else 'completed' if successful_llm else 'degraded'
    if not best:
        status = 'fallback_only'
    report = {'version': __version__, 'status': status, 'mode': 'offline' if config.offline else 'llm',
              'task': context, 'config': vars(config), 'profile': data_profile, 'split': split, 'experiments': history,
              'best': best, 'fallback_metrics': fallback_metrics, 'ensemble': ensemble, 'final_fit': final,
              'stop_reason': stop_reason, 'llm': {'calls': researcher.calls if researcher else 0,
              'tokens': researcher.spent if researcher else 0, 'successful_experiments': successful_llm, 'error': llm_error,
              'pending_at_finish': bool(pending and pending.future and not pending.future.done())},
              'seconds': time.monotonic()-started, 'submission': str(output), 'run_dir': str(root)}
    write_json(root / 'report.json', report)
    render_report(root, report)
    journal.event('finish', status)
    return report


def select_ensemble(root, history, best, folds, scorer, metric, maximize):
    best_pred = np.load(root / best['id'] / 'validation.npy', allow_pickle=False)
    current = best_pred.copy()
    scores = best['fold_scores']
    members = [(best, 1.)]
    records = []
    # Choose a partner and weight using ONLY the first fold; confirm on every
    # other fold. Candidate discovery still uses these folds: this is a guard,
    # not an independent estimate of generalization.
    n = len(folds[0][1])
    choices = []
    for candidate in sorted([h for h in history if h.get('status') == 'ok' and h['id'] != best['id']], key=lambda h: h['score'], reverse=maximize)[:8]:
        pred = np.load(root / candidate['id'] / 'validation.npy', allow_pickle=False)
        for weight in [.2, .35, .5]:
            blend = (1-weight)*current+weight*pred
            _, _, fs = scorer(blend)
            choices.append((fs[0], candidate, weight, fs))
    if choices:
        _, candidate, weight, fs = sorted(choices, key=lambda v: v[0], reverse=maximize)[0]
        gains = [a-b if maximize else b-a for a, b in zip(fs, scores)]
        records = gains
        if min(gains) > 1e-6:
            members = [(best, 1-weight), (candidate, weight)]
    return {'status': 'accepted' if len(members)>1 else 'rejected', 'fold_gains': records,
            'members': [{'id': h['id'], 'weight': w} for h, w in members]}, members
