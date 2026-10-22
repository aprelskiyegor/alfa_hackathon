# Первый этап реализации плана v4 — 22 октября 2026

## Реализовано

- Benchmark оценивает финальный CSV на внешнем held-out test. Метки остаются
  в evaluator-процессе и не записываются во входы агента. Это разделение API,
  а не полноценный OS sandbox.
- Парные прогоны, несколько seeds, фиксированный family-reference, dummy,
  hashes данных/источника/outer split и команды запуска. Сравнение отклоняется
  при несовпадении inputs, splits и budgets.
- Binary F1-калибровка оптимизирует F1 указанного класса: точный поиск порога
  O(n log n), включая ties. Macro/Weighted F1 и Accuracy используют свои
  целевые функции. Для ROC AUC/LogLoss настройка меток отключена.
- Positive class: `--positive-class label`, либо строка `positive_class: label`
  / `Положительный класс: label` в task.md. Без объявления сохраняется
  последний сортированный класс, а источник записывается в TaskSpec.
  Произвольное естественное описание положительного класса не разбирается.
- Отчёты содержат mean-fold, pooled, primary, разброс и число повторных
  validation records. `--selection-score` фиксируется до поиска; default
  `fold_mean` сохранён. Pooled repeated holdout включает повторные records
  и не является независимой итоговой оценкой.
- На небольших невременных таблицах проверяется ранний линейный кандидат.
  Это общая альтернатива деревьям; есть компромисс короткого поиска ниже.

## Протокол и результаты

14 наборов × seeds 42/43. Реальные: Iris, Wine, Breast Cancer, Digits,
Diabetes, Titanic. Ещё восемь synthetic: binary F1, LogLoss,
пропуски/категории, линейные RMSE/MAE/R², group и temporal entities.
У imbalanced положительная метка `alert` сортируется первой.

Прежний код — коммит `639aa2d`, извлечённый во временный каталог без
переключения веток. Он запущен через тот же новый evaluator с теми же outer
splits. Дополнительно обучен фиксированный linear-reference. Всего по 28
запусков новой, прежней и reference моделей: все с валидным CSV и final fit.

Ресурс: один поток, номинально 35 секунд, общий жёсткий cutoff 37 секунд
(одинаковый допуск supervisor), максимум четыре agent trials. Reference может
завершиться раньше и не использует оставшееся время на HPO. Это короткий
screening, не трёхчасовая оценка и не сравнение с полноценным AutoML.

| Набор / метрика | Прежний агент, среднее seeds | Новый агент |
|---|---:|---:|
| Imbalanced / binary F1 ↑ | 0.57566 | 0.71429 |
| Signed linear regression / RMSE ↓ | 34.17620 | 3.77610 |
| Linear MAE ↓ | 23.02528 | 3.03311 |
| Linear R² ↑ | 0.94278 | 0.99930 |
| Grouped entities / RMSE ↓ | 2.93746 | 2.73544 |
| Diabetes / RMSE ↓ | 53.90396 | 53.03915 |
| Titanic / Macro F1 ↑ | 0.79637 | 0.78637 |

По 28 seed-парам: **14 улучшений, 12 совпадений, 2 ухудшения**.
Все результаты: [generalization_v5_results.json](generalization_v5_results.json).
Три метрики одной synthetic линейной структуры не являются тремя независимыми
подтверждениями; два seeds не заменяют новые датасеты. Наборы — development,
не locked. Успех на неизвестных задачах пока не доказан.

## Сохранённые ухудшения

- Diabetes seed 42: RMSE 51.9833 → 52.9038. Внутренний лидер не стал внешним.
- Titanic seed 43: Macro F1 0.82544 → 0.80543. В четырёх trials новый линейный
  кандидат занял слот balanced LightGBM. Ранняя диверсификация полезна не
  всем коротким поискам. Нужна оценка cost-aware scheduling при достаточном
  trial budget, затем locked-проверка, без правила по имени Titanic.
- Iris seed 42: internal около 0.979, external 0.89975, linear-reference
  0.93333. Новый отчёт показывает разрыв вместо выдачи internal за test quality.
- Большие реальные задачи и frozen-strategy/locked-data прогон ещё впереди.
  Sample weights, multiclass probability output, metric-aware early stopping,
  TPE и probability ensembles в этой итерации не реализованы.

## Источник Titanic

[seaborn-data](https://github.com/mwaskom/seaborn-data/blob/master/titanic.csv),
891 размеченная строка. `alive` полностью дублирует `survived` и удалено до
split. Исключены также class, who, adult_male, embark_town, alone; остаются
pclass, sex, age, sibsp, parch, fare, embarked, deck. SHA256 и исключения:
[benchmark_local.example.json](benchmark_local.example.json).
CSV находится в игнорируемом `runs/benchmark-data/`, не входит в Git/ZIP.
Загрузка для development выполнена отдельно от агента.

## Воспроизведение

```bash
.venv/bin/python scripts/benchmark_suite.py --run-dir runs/check-v5 --seeds 42 43
.venv/bin/python scripts/compare_benchmarks.py runs/check-v5
.venv/bin/python scripts/benchmark_suite.py --run-dir runs/check-titanic \
  --datasets-manifest docs/benchmark_local.example.json --cases titanic --seeds 42 43
```

Последняя команда требует локального Titanic с зафиксированным hash.
Для дальнейшей оценки увеличить `--time-budget`/`--max-trials`, например
300 секунд/1000 trials, задав их до сравнения. `--entry /path/to/old/solution.py
--variants agent` проверяет прежнюю версию; `compare_benchmarks.py OLD NEW`
проверяет сопоставимость. Операции загрузки/обучения без сети в submission
сохранены; внешние benchmark-данные нужны только разработке.

**29/29 тестов прошли за 39.933 с**: explicit/first positive class,
вероятностный column order, exact F1 против brute force, CV-агрегаты,
внешний CSV/ID, time/group split, checksum и исключение target-copy,
сопоставимость benchmark, прежние leakage/API/ZIP проверки.
Локальные HTTP-тесты выполнялись с разрешёнными сокетами. Платных LLM-вызовов
нет; качество AutoResearch с настоящей Qwen пока отдельно не измерено.

## Общий прогресс v4

Готов этап 1 — независимый evaluator. В этапах 2–5 выполнены binary-контракт,
отчётность folds и один generic кандидат. Следующий шаг: остальные output/
metric contracts и cost-aware поиск, потом более крупный real-data benchmark
и locked-suite. Платформенные Docker/soak/API проверки сохраняются в плане.
