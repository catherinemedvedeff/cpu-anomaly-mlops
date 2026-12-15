# CI и автоматические тесты

[Workflow](../.github/workflows/ci.yml) запускается на `ubuntu-24.04` при push в `main`, pull request в `main` и вручную (`workflow_dispatch`). Настройки доступа минимальны (`contents: read`); checkout не сохраняет credentials. Не используются VPS, GitHub Secrets или серверные хранилища.

| Job | Проверки |
|---|---|
| `tests (ml)` | Подготовка данных, признаки и метрики, 26 тестовых случаев |
| `tests (lifecycle)` | Обучение, оценка, интеграция с MLflow, логика Quality Gate и этапы ML-пайплайна, 41 тестовый случай |
| `tests (api)` | FastAPI, inference, валидация, логирование и мониторинг, 34 тестовых случая |
| `model-quality` | Обучение на train, оценка на eval и Quality Gate во временном MLflow |
| `airflow-check` | Импорт, сериализация DAG, TaskFlow и наследование MLflow-настроек в образе Airflow 3.4.0 без доступа к сети |
| `docker-build` | Сборка FastAPI по lock-файлу, ID и размер образа, проверка UID/GID `10001:10001` |

Все шесть jobs независимы и могут выполняться параллельно. Три категории pytest создаются через `strategy.matrix` и используют общие шаги установки uv 0.13.10, Python из `.python-version` и зависимостей через `uv sync --locked`. При сбое одной категории остальные продолжают работу благодаря `fail-fast: false`. CI не регистрирует и не публикует модель.

## Запуск CI

После размещения workflow в репозитории GitHub откройте вкладку **Actions**, выберите workflow **CI** и нажмите **Run workflow**, затем выберите нужную ветку и подтвердите запуск. Для ручного запуска workflow с `workflow_dispatch` должен быть доступен в ветке по умолчанию. Также CI запускается автоматически при push или pull request в `main`. В конкретном запуске откройте job для просмотра шагов и логов; отчёт Quality Gate, если он был создан, доступен в разделе Artifacts.

## Реальный Quality Gate

Job `model-quality` поднимает отдельный MLflow 3.16.1 с SQLite и временными артефактами, ждёт endpoint `/health` с ограничением числа попыток, создаёт эксперимент `cpu-anomaly-detection` и запускает `uv run --locked python -m scripts.check_quality`. Скрипт вызывает существующие `train_with_tracking`, `evaluate_with_tracking` и `check_quality`, используя `params.yaml`, train, eval и манифест сценариев. Результаты — `artifacts/ci/`, отчёт `quality-gate.json` сохраняется как Actions artifact даже при FAIL, если создан. Временный сервер останавливается при выходе из шага. На пустом Registry действует абсолютный порог F1 >= 0.25; только фактический PASS даёт exit code 0.

Для самостоятельного прогона того же скрипта без Airflow запустите [локальный MLflow и создайте эксперимент](../README.md#2-mlflow-3161), затем из корня проекта выполните:

```bash
uv run --locked --env-file .env python -m scripts.check_quality
```

Скрипт использует `MODEL_NAME` и `MODEL_ALIAS` из окружения. Если alias уже опубликован в выбранном Registry, дополнительно проверяется отсутствие регрессии; если Registry пуст, действует только абсолютный порог. Отчёты сохраняются в `artifacts/ci/` (при повторном прогоне одноимённые файлы перезаписываются). Скрипт не изменяет опубликованный alias.

## Автоматические тесты

Весь набор из 101 тестового случая запускается из корня проекта.

```bash
uv run --locked python -m pytest -q
```

Для запуска отдельных категорий используйте те же команды, что и в CI.

```bash
# ml
uv run --locked python -m pytest -q tests/test_preprocessing.py tests/test_features.py tests/test_metrics.py

# lifecycle
uv run --locked python -m pytest -q tests/test_ml_pipeline.py tests/test_quality_gate.py tests/test_airflow_pipeline.py

# api
uv run --locked python -m pytest -q tests/test_api.py
```

| Категория | Файл | Проверки |
|---|---|---|
| ml | `test_features.py`, `test_preprocessing.py`, `test_metrics.py` | Признаки, обработка, warm-up, изоляция рядов, расчёт метрик |
| lifecycle | `test_ml_pipeline.py` | Обучение, inference, оценка, конфигурация Tracking и FastAPI, связь run и Logged Model, SHA-256 и защита от подмены оценки в локальном MLflow с SQLite |
| lifecycle | `test_quality_gate.py` | Порог, отсутствие регрессии, сопоставимость результатов, первый выпуск, некорректная или отсутствующая F1 и технические ошибки |
| lifecycle | `test_airflow_pipeline.py` | Файловый обмен, SHA, изоляция запуска, отказ, блокировка повторов и логи |
| api | `test_api.py` | HTTP, схемы, загрузка модели, логирование, экспорт метрик и окружение |

В `test_quality_gate.py` правила допуска проверяются на заданных в тестах результатах MLflow. В `model-quality` результат для Quality Gate получают обучением модели и оценкой на репозиторном eval-наборе.

Отдельный [`check_airflow_dag.py`](../tests/check_airflow_dag.py) проверяет импорт и сериализацию, цепочку из шести задач, отсутствие параметров и retry, один активный запуск, вычисление пути проекта и `ML_PROJECT_DIR`. Для проверки совместимости с Airflow во временном проекте создаётся один изолированный Python и минимальные заглушки ML-этапов. Штатное шаблонирование и выполнение настоящих операторов DAG проверяет передачу идентификаторов и наследование синтетических MLflow-настроек, в том числе без авторизации. Не запускаются Scheduler, API Server, реальные ML-этапы или внешний MLflow.

## Подтверждённые исторические результаты CI

Проверки ниже выполнены на прежней архитектуре до рефакторинга; текущий workflow ещё требует отдельного прогона.

| Запуск | Результат | Workflow | `tests` | `docker-build` | `airflow-check` |
|---|---|---:|---:|---:|---:|
| Первый успешный CI | `tests` прошёл | — | 28 с | — | — |
| CI №4 | `tests` и `docker-build` прошли | 86 с | 24 с | 56 с | — |
| CI №9, коммит `9958179` | Все три job прошли | 98 с | 29 с | 46 с | 63 с |

В CI №4 на коммите `1e09cbb5eb95c1fcf306a248b72382f36aade3fa` собран образ `sha256:89cd14a0933df1c896deb2030abf8a3f7ae5bef011ab186c9ab0a28ce9c5d177`. Размер составил 789147118 байт. В поле `User` образа указано `10001:10001`.

### Проверки с намеренным падением теста

| Ветка | Результат pytest | Код выхода | Результат workflow |
|---|---|---:|---|
| `test/ci-failure` | `1 failed, 41 passed, 1 warning in 3.46s` | 1 | В PR в `main` намеренный сбой остановил job `tests`. После удаления теста успешный CI подтверждён вручную. PR закрыт без merge. |
| `test/ci-build-block` | `1 failed, 41 passed, 1 warning in 4.71s` | 1 | Job `tests` завершился ошибкой. Пропуск `docker-build` и удаление временной ветки подтверждены вручную. PR не объединялся с `main`. |

## Исторический выпуск модели и FastAPI

В прежней архитектуре отдельный job `release` передавал Git SHA на VPS, запускал Airflow, публикацию и деплой. Сейчас он удалён: выпуск и rollback выполняются вручную. Ниже зафиксированы прежние результаты.

| Релиз | Эксперимент | Подтверждённый результат |
|---|---|---|
| `model-v1.5.0` | Отрицательный сценарий автоматического запуска Airflow | Выпуск заблокирован |
| `model-v1.6.0` | Автоматический выпуск модели | Registry Version 6 |
| `model-v1.6.0` | Деплой ранее опубликованной модели | FastAPI Version 4 → 6 |
| `model-v1.7.0` | Отрицательный сценарий с кандидатом V1 | Airflow `failed`, деплой пропущен, exit 1 |
| `model-v1.8.0` | Намеренная ошибка проверки Docker-образа | Version 7 опубликована, автоматический rollback на Version 6, exit 2 |
| `model-v1.8.0`, повтор | Сквозной CI/CD | Version 8, автоматический деплой |
| Ручной rollback | Возврат предыдущего рабочего релиза | Version 8 → 6 |
| `model-v1.9.0` | Сквозной CI/CD с мониторингом FastAPI | Version 9, автоматический деплой |

После ручного rollback обе системы использовали **Version 6**, Random Forest V3, F1 на eval ≈ **0.3670**. MLflow run ID `85c142777745433382f6279591f250bd`, Git-тег `model-v1.6.0`, Git SHA `15f379778f61f2a44d19b1ca532b7009a295c489`. Docker image ID `sha256:77f1c47d62434ef62fffa31a1183f248a1a8a22f8beea4e20e3816ff1b382225`.

### Workflow №23

Workflow для `model-v1.9.0` на коммите `98cf90a328eeecd4da7cf10db544e41a57ec442d` завершился со статусом **Success**. Airflow DAG Run — `manual__release__59cd3bb729d149b1a0b5b9c3a503a983`.

| Этап | Продолжительность |
| --- | ---: |
| Workflow целиком | 8 мин 35 с |
| `tests` | 24 с |
| `airflow-check` | 1 мин 2 с |
| `docker-build` | 55 с |
| `release` | 6 мин 55 с |

Подтверждённое состояние прежней серверной архитектуры на 10.12.2026. Alias `champion` и FastAPI указывают на **Version 9**, Random Forest V3, MLflow run ID `87a195ef1cd64dff9354e280e59b2e97`. Предыдущий рабочий релиз — **Version 6**. См. [проверку мониторинга на VPS](monitoring.md#результаты-проверки-на-vps).

На прежней архитектуре автоматический rollback подтверждён при ошибке подготовки образа до замены контейнера. Восстановление после неудачного старта нового контейнера отдельно не проверялось. Ручной rollback подтверждён. Эти результаты не являются проверкой текущего локального сценария.
