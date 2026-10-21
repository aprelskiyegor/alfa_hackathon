"""Standalone, escaped HTML report: portable for an offline demonstration."""
from html import escape
from pathlib import Path


def render_report(root, report):
    e = lambda x: escape(str(x))
    rows = []
    for trial in report["experiments"]:
        score = trial.get("score")
        value = f"{score:.6f}" if score is not None else "—"
        rows.append(f"<tr><td>{e(trial['id'])}</td><td>{e(trial['candidate'].get('family', 'invalid'))}</td>"
                    f"<td>{e(trial['hypothesis'])}<small>{e(trial.get('rationale', ''))}</small></td>"
                    f"<td>{value}</td><td>{e(trial['status'])}</td><td>{trial['seconds']:.1f} с</td></tr>")
    best = report.get("best")
    best_value = f"{best['score']:.6f}" if best else "Резервный ответ"
    diagnostics = ""
    if best:
        importance = best.get("importance", {})
        maximum = max(importance.values(), default=1) or 1
        bars = "".join(f'<div class="importance"><code>{e(k)}</code><div><i style="width:{100*v/maximum:.1f}%"></i></div><span>{v:.2f}</span></div>'
                       for k, v in list(importance.items())[:12])
        if bars:
            diagnostics += f"<h3>Наиболее важные признаки лидера</h3>{bars}"
        per_class = best.get("diagnostic", {}).get("per_class", {})
        class_rows = "".join(f"<tr><td>{e(label)}</td><td>{values['precision']:.3f}</td><td>{values['recall']:.3f}</td><td>{values['f1-score']:.3f}</td><td>{values['support']:.0f}</td></tr>"
                             for label, values in per_class.items() if label not in {"accuracy", "macro avg", "weighted avg"} and isinstance(values, dict))
        if class_rows:
            diagnostics += f"<h3>Качество по классам</h3><div class='scroll'><table><tr><th>Класс</th><th>Precision</th><th>Recall</th><th>F1</th><th>Примеры</th></tr>{class_rows}</table></div>"
        errors = best.get("diagnostic", {}).get("absolute_error_quantiles")
        if errors:
            diagnostics += f"<p>Абсолютная ошибка: медиана {errors[0]:.3f}, 90-й перцентиль {errors[1]:.3f}, 99-й перцентиль {errors[2]:.3f}.</p>"
    profile = report["profile"]
    missing = profile.get("missing_fraction", {})
    facts = "".join(f"<li>{e(k)}: {100*v:.1f}% пропусков</li>" for k,v in missing.items())
    if profile.get("class_counts"):
        facts += "".join(f"<li>{e(k)}: {v:,} примеров</li>" for k,v in profile["class_counts"].items())
    timeline = []
    for item in report["experiments"]:
        label = "Принято" if item.get("accepted") else "Без улучшения / ошибка"
        timeline.append(f"<article><span>{e(item['id'])} · {e(label)}</span><h3>{e(item['hypothesis'])}</h3>"
                        f"<p>{e(item.get('rationale',''))}</p><p>{e(item.get('error',''))}</p></article>")
    html = f"""<!doctype html><html lang="ru"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Ruzik Research · Отчёт</title>
<style>
:root{{font-family:Inter,system-ui,sans-serif;color:#192133;background:#f4f5f8}}*{{box-sizing:border-box}}
body{{margin:0}}header{{background:#142033;color:white;padding:44px max(5vw,20px)}}
header b{{color:#ff5260;letter-spacing:.16em;font-size:12px}}h1{{font-size:clamp(28px,4vw,46px);margin:14px 0}}
header p{{color:#bec9da}}main{{max-width:1280px;margin:auto;padding:28px 24px}}.cards{{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:16px}}
.card,section,article{{background:white;border:1px solid #e4e7ef;border-radius:16px;padding:22px}}.card strong{{display:block;font-size:25px;margin-top:10px}}
.card span,small{{color:#69758b}}section{{margin:24px 0}}h2{{font-size:21px}}table{{border-collapse:collapse;width:100%;text-align:left;font-size:14px}}
td,th{{padding:14px 9px;border-bottom:1px solid #e9edf3;vertical-align:top}}small{{display:block;margin-top:8px;max-width:560px}}
.scroll{{overflow:auto}}article{{margin:12px 0;background:#fafbfe}}article span{{font-size:12px;color:#c32c3a}}article h3{{font-size:16px}}
li{{margin:7px 0}}footer{{color:#69758b;font-size:13px;padding:20px 0}}code{{overflow-wrap:anywhere}}
.importance{{display:grid;grid-template-columns:minmax(120px,220px) 1fr 50px;gap:14px;align-items:center;margin:12px 0;font-size:13px}}
.importance div{{background:#f0f2f7;border-radius:5px;height:9px}}.importance i{{display:block;height:9px;background:#ef4053;border-radius:5px}}
</style><header><b>RUZIK RESEARCH / ALFA HACKATHON</b><h1>От гипотезы к измеренному результату</h1>
<p>Автономное исследование табличной ML-задачи · {e(report['task']['task_type'])} · {e(report['status'])}</p></header>
<main><div class="cards"><div class="card"><span>Лучшая локальная {e(report['task']['metric'])}</span><strong>{best_value}</strong></div>
<div class="card"><span>Эксперименты</span><strong>{len(report['experiments'])}</strong></div>
<div class="card"><span>Время работы</span><strong>{report['seconds']:.1f} с</strong></div>
<div class="card"><span>LLM-запросы / токены</span><strong>{report['llm']['calls']} / {report['llm']['tokens']}</strong></div></div>
<section><h2>Задача и результат</h2><p>Таргет: <code>{e(report['task']['target'])}</code>. Валидация: {e(report['split']['strategy'])}.</p>
<p>Train: {profile['train_shape'][0]:,} строк. Test: {profile['test_shape'][0]:,} строк. Признаков: {len(report['task']['features'])}.</p>
<p>Финальное обучение: {e(report['final_fit']['status'])}. Submission: <code>{e(report['submission'])}</code>.</p>
<p>Это локальная оценка на train holdout. Метки скрытого test недоступны; официальный score здесь не рассчитывается.</p></section>
<section><h2>Сравнение экспериментов</h2><div class="scroll"><table><thead><tr><th>Опыт</th><th>Модель</th><th>Гипотеза</th><th>Метрика</th><th>Статус</th><th>Время</th></tr></thead><tbody>{''.join(rows)}</tbody></table></div></section>
<section><h2>Диагностика лучшей модели</h2>{diagnostics or '<p>Нет успешных моделей для диагностики.</p>'}</section>
<section><h2>Цикл исследования</h2>{''.join(timeline) or '<p>Выполнен только резервный прогноз.</p>'}</section>
<section><h2>Особенности данных</h2><ul>{facts or '<li>Пропусков не обнаружено</li>'}</ul></section>
<footer>Ruzik Research · версия {e(report['version'])} · Режим: {e(report['mode'])}. Причина остановки: {e(report['stop_reason'])}</footer></main></html>"""
    Path(root, "report.html").write_text(html, encoding="utf-8")
