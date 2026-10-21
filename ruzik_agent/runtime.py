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


def run_worker(root, request, timeout, memory_mb):
    write_json(root / "request.json", request)
    package_root = str(Path(__file__).resolve().parent.parent)
    # Drop secrets/proxy settings; numerical libraries receive explicit thread limits.
    env = {"PATH": os.defpath, "PYTHONPATH": package_root, "PYTHONIOENCODING": "utf-8",
           **{name: str(request["threads"]) for name in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"]}}
    started = time.monotonic()
    with (root / "stdout.log").open("w") as out, (root / "stderr.log").open("w") as err:
        process = subprocess.Popen([sys.executable, "-m", "ruzik_agent.worker", str(root / "request.json")],
                                   cwd=root, stdout=out, stderr=err, env=env, start_new_session=os.name == "posix")
        reason = None
        peak = 0
        try:
            while process.poll() is None:
                if time.monotonic() - started > timeout:
                    reason = "Превышен лимит времени процесса"
                    break
                try:
                    parent = psutil.Process(process.pid)
                    rss = sum(p.memory_info().rss for p in [parent] + parent.children(recursive=True) if p.is_running())
                    peak = max(peak, rss)
                    if rss > memory_mb*1024**2:
                        reason = "Превышен лимит памяти процесса"
                        break
                except psutil.Error:
                    pass
                time.sleep(.15)
        finally:
            stop_process(process)
        write_json(root / "process.json", {"returncode": process.returncode, "peak_rss_mb": round(peak/1024**2, 2),
                                           "seconds": time.monotonic()-started, "stop_reason": reason})
    if reason or process.returncode:
        tail = (root / "stderr.log").read_text(errors="replace")[-4000:]
        raise RuntimeError(reason or tail or f"worker exit {process.returncode}")
    return json.loads((root / "result.json").read_text())


def initial_candidates(task_type):
    return [
        {"family": "catboost", "params": {}, "hypothesis": "Нативная обработка категорий даёт устойчивую отправную точку"},
        {"family": "extra_trees" if task_type == "regression" else "lightgbm", "params": {}, "hypothesis": "Другое семейство деревьев улучшит качество на том же split"},
        {"family": "lightgbm" if task_type == "regression" else "extra_trees", "params": {}, "hypothesis": "Сравнение третьего семейства проверит зависимость результата от алгоритма"},
    ]


def offline_candidates(task_type):
    if task_type == "classification":
        return [{"family": "catboost", "params": {"auto_class_weights": "SqrtBalanced"}, "hypothesis": "Умеренные веса улучшат F1 редких классов"},
                {"family": "catboost", "params": {}, "decision": "macro_calibrated",
                 "hypothesis": "Пороговые поправки, выбранные на внутренней calibration-выборке, улучшат Macro F1"},
                {"family": "lightgbm", "params": {"class_weight": "balanced", "num_leaves": 63}, "hypothesis": "Балансировка и более сложные деревья улучшат Macro F1"}]
    return [{"family": "catboost", "params": {"depth": 8, "iterations": 700}, "hypothesis": "Более глубокие деревья улучшают моделирование взаимодействий"},
            {"family": "extra_trees", "params": {"min_samples_leaf": 1, "n_estimators": 350}, "hypothesis": "Более детальные листья снизят ошибку на неоднородных объектах"}]


def run(config):
    started = time.monotonic()
    deadline = started + config.time_budget
    task, train, test, template = load_task(config.task, config.target, config.task_type, config.metric)
    root = Path(config.run_dir).resolve() if config.run_dir else Path("runs") / (time.strftime("%Y%m%d-%H%M%S") + "-" + task.path.parent.name)
    root = root.resolve()
    if (root / "events.jsonl").exists():
        raise ValueError("Каталог запуска уже используется; укажите новый --run-dir")
    journal = Journal(root)
    output = Path(config.output).resolve() if config.output else task.path.parent / "submission.csv"
    journal.event("start", "Запуск Ruzik Research", task=task.context(), mode="offline" if config.offline else "llm")
    data_profile = profile(task, train, test)
    write_json(root / "task.json", task.context())
    write_json(root / "profile.json", data_profile)
    a, b, split = make_split(task, train, config.seed, config.split, config.group_column, config.time_column)
    inputs = hashlib.sha256()
    for name, file in sorted(task.files.items()):
        inputs.update(name.encode())
        with open(file, "rb") as stream:
            for chunk in iter(lambda: stream.read(1024*1024), b""):
                inputs.update(chunk)
    split["input_fingerprint"] = inputs.hexdigest()
    np.savez(root / "split.npz", train_indices=a, validation_indices=b)
    write_json(root / "split.json", split)
    bundle = {"X": train[task.features], "y": train[task.target], "test": test[task.features],
              "context": task.context(), "train_indices": a, "validation_indices": b}
    bundle_path = root / "data.joblib"
    joblib.dump(bundle, bundle_path)
    probabilistic = task.metric in PROBABILITY_METRICS
    dummy = DummyClassifier(strategy="prior" if probabilistic else "most_frequent") if task.task_type == "classification" else DummyRegressor(strategy="mean")
    dummy.fit(train[task.features].iloc[a], train[task.target].iloc[a])
    def fallback_predict(frame):
        if probabilistic:
            return dummy.predict_proba(frame)[:, list(dummy.classes_).index(task.classes[-1])]
        return dummy.predict(frame)
    fallback_metrics, _ = evaluate(task.context(), train[task.target].iloc[b], fallback_predict(train[task.features].iloc[b]))
    write_submission(task, test, fallback_predict(test[task.features]), output)
    journal.event("fallback", "Резервный валидный submission сохранён", metrics=fallback_metrics, output=str(output))
    history, best, seen = [], None, set()
    reserve = max(10, .2*config.time_budget)
    researcher = None
    llm_error = None
    if not config.offline:
        try:
            from .llm import Researcher
            researcher = Researcher(config.max_tokens, config.llm_timeout)
        except Exception as error:
            llm_error = str(error)
            journal.event("llm_unavailable", llm_error)
    available = data_profile["available_packages"]
    installed = lambda candidate: available.get({"extra_trees": "scikit-learn", "linear": "scikit-learn"}.get(candidate["family"], candidate["family"])) is not None
    queue = [candidate for candidate in initial_candidates(task.task_type) if installed(candidate)][:config.initial_trials]
    if config.offline:
        queue += [candidate for candidate in offline_candidates(task.task_type) if installed(candidate)]
    stop_reason = "Лимит экспериментов"
    successful_llm = 0
    try:
        for index in range(config.max_trials):
            remaining = deadline - time.monotonic()
            if remaining < reserve + 3:
                stop_reason = "Оставлен резерв финального обучения"
                break
            source = "baseline"
            if queue:
                candidate = queue.pop(0)
            elif researcher:
                source = "llm"
                try:
                    proposal = researcher.propose(task, data_profile, history, remaining, max(1, remaining-reserve))
                    journal.event("llm_proposal", proposal.get("hypothesis", proposal.get("reason", "Ответ LLM")), proposal=proposal,
                                  tokens=researcher.spent)
                    if proposal["action"] == "finish":
                        stop_reason = proposal.get("reason", "LLM завершила исследование")
                        break
                    candidate = {k: v for k, v in proposal.items() if k != "action"}
                except ValueError as error:
                    llm_error = f"Ошибка формата LLM: {error}"
                    journal.event("llm_format_error", llm_error)
                    stop_reason = "Исчерпан лимит попыток после ошибок формата LLM"
                    continue
                except Exception as error:
                    llm_error = f"{type(error).__name__}: {error}"
                    journal.event("llm_error", llm_error)
                    stop_reason = "Ошибка API/ответа LLM; сохранён лучший доступный ответ"
                    break
            else:
                stop_reason = "Офлайн-план завершён" if config.offline else "LLM недоступна; завершено базовое сравнение"
                break
            stop_reason = "Лимит экспериментов"
            trial_root = root / f"trial_{index+1:03d}"
            trial_root.mkdir()
            trial_start = time.monotonic()
            result = {"id": trial_root.name, "source": source,
                      "hypothesis": candidate.get("hypothesis", "Проверка конфигурации"),
                      "rationale": candidate.get("rationale", "Сравнение на фиксированной валидации"),
                      "candidate": candidate, "status": "error", "seconds": 0, "accepted": False}
            journal.event("hypothesis", result["hypothesis"], trial=result["id"], candidate=candidate)
            try:
                validate_candidate(candidate)
                model_config = {k: candidate.get(k, default) for k, default in [("family", ""), ("params", {}), ("features", "raw"), ("feature_code", ""), ("decision", "default")]}
                digest = hashlib.sha256(json.dumps(model_config, sort_keys=True).encode()).hexdigest()
                if digest in seen:
                    raise ValueError("Повтор уже проверенной конфигурации")
                seen.add(digest)
                if candidate.get("feature_code"):
                    (trial_root / "features.py").write_text(candidate["feature_code"], encoding="utf-8")
                request = {"bundle": str(bundle_path), "candidate": model_config, "mode": "trial", "seed": config.seed, "threads": config.threads}
                available = deadline - time.monotonic() - reserve
                if available < 1:
                    raise RuntimeError("Недостаточно времени после LLM-запроса")
                worker = run_worker(trial_root, request, min(config.trial_timeout, available), config.memory_mb)
                predictions = np.load(trial_root / "validation.npy", allow_pickle=False)
                metrics, diagnostic = evaluate(task.context(), train[task.target].iloc[b], predictions)
                write_json(trial_root / "evaluation.json", {"metrics": metrics, "diagnostic": diagnostic, "importance": worker["importance"], "calibration": worker.get("calibration")})
                score = metrics[task.metric]
                reference = best["score"] if best else fallback_metrics[task.metric]
                accepted = score > reference if task.metric in MAXIMIZE else score < reference
                result.update(status="ok", score=score, metrics=metrics, accepted=accepted,
                              train_seconds=worker["train_seconds"], importance=worker["importance"], diagnostic=diagnostic)
                if source == "llm":
                    successful_llm += 1
                if accepted:
                    write_submission(task, test, np.load(trial_root / "test.npy", allow_pickle=False), output)
                    best = result
                    reserve = max(10, worker["train_seconds"]*len(train)/len(a)*1.6 + 10)
                journal.event("measurement", f"{task.metric}={score:.6f}; " + ("новый лидер" if accepted else "лидер сохранён"),
                              trial=result["id"], metrics=metrics, accepted=accepted, final_reserve=round(reserve, 1))
            except Exception as error:
                result["error"] = f"{type(error).__name__}: {error}"[-4500:]
                journal.event("trial_error", result["error"], trial=result["id"])
            result["seconds"] = time.monotonic()-trial_start
            history.append(result)
            write_json(trial_root / "summary.json", result)
            write_json(root / "experiments.json", history)
            if best:
                write_json(root / "best.json", best)
    finally:
        if researcher:
            researcher.close()
    final = {"status": "skipped", "reason": "Ни одна модель не улучшила резервный прогноз"}
    if best and deadline-time.monotonic() > 3:
        final_root = root / "final"
        final_root.mkdir()
        journal.event("final_fit", "Обучение лучшей конфигурации на полном train", winner=best["id"])
        try:
            request = {"bundle": str(bundle_path), "candidate": best["candidate"], "mode": "final", "seed": config.seed, "threads": config.threads}
            worker = run_worker(final_root, request, max(1, deadline-time.monotonic()-2), config.memory_mb)
            write_submission(task, test, np.load(final_root / "test.npy", allow_pickle=False), output)
            final = {"status": "ok", "seconds": worker["seconds"], "model": str(final_root / "model.joblib")}
        except Exception as error:
            final = {"status": "failed", "reason": str(error)[-4500:], "fallback": "Лучшая holdout-модель уже сохранила submission"}
            journal.event("final_fit_error", final["reason"])
    elif best:
        final = {"status": "skipped", "reason": "Исчерпан бюджет; сохранён прогноз holdout-модели"}
    status = "offline" if config.offline else "completed" if successful_llm else "degraded"
    if best is None:
        status = "fallback_only"
    report = {"version": __version__, "status": status, "mode": "offline" if config.offline else "llm",
              "task": task.context(), "config": vars(config), "profile": data_profile, "split": split, "experiments": history,
              "best": best, "fallback_metrics": fallback_metrics, "final_fit": final, "stop_reason": stop_reason,
              "llm": {"calls": researcher.calls if researcher else 0, "tokens": researcher.spent if researcher else 0,
                      "successful_experiments": successful_llm, "error": llm_error},
              "seconds": time.monotonic()-started, "submission": str(output), "run_dir": str(root)}
    write_json(root / "report.json", report)
    render_report(root, report)
    journal.event("finish", f"Готово: {status}; submission={output}; report={root / 'report.html'}")
    return report
