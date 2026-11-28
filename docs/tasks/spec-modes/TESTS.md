# Проверки

Модульные проверки каталога, сборки промпта, runner и обработки журналов:

```sh
python -m pytest -q tests/test_hints.py tests/test_prompts.py tests/test_runner_modes.py tests/test_compare_spec_modes.py
```

Сценарий tests/test_modes_e2e.py требует явного SPEC_RUN_E2E=1, локального
тестового HTTP-сервера и обучения табличных моделей. На финальной ревизии этот
сценарий не запускался. Сравнительные результаты качества отсутствуют.
