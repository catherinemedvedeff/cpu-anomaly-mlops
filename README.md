# cpu-anomaly-mlops

Учебный проект по жизненному циклу ML-модели для обнаружения аномалий загрузки CPU.

**Путь В — классический ML.** Проект не требует LLM, платных API, GPU или облачных сервисов для локального запуска.

Целевой пользователь — инженер, отвечающий за мониторинг и эксплуатацию вычислительной инфраструктуры. Модель помогает выявлять аномальное поведение загрузки CPU по временным рядам телеметрии: оценивает вероятность аномалии после warm-up и возвращает бинарное предсказание. Результат используется как дополнительный сигнал для диагностики; решения об управлении инфраструктурой принимает человек. Это учебный прототип, а не готовая промышленная система мониторинга.

Random Forest обучается на синтетических данных, validation используется для исследования, независимый eval — для проверки качества выпуска.

## Архитектура и жизненный цикл

```mermaid
flowchart TD
    Git["Git: код, CSV, конфигурация, uv.lock"] --> Dag["Airflow: локальный TaskFlow DAG"]
    Dag --> Work["ML-задачи в .venv"]
    Work --> Artifacts["Артефакты каждого DAG Run"]
    Work --> MLflow["Локальный MLflow: Tracking и Registry"]
    MLflow --> Model["Опубликованная версия по alias"]
    Model --> Service["FastAPI / Docker"]
    Service --> Metrics["Логи и /metrics"]
```

Python 3.12, uv, pandas, NumPy, scikit-learn, Jupyter, Git, MLflow и Airflow. Версии CSV фиксируются Git и SHA-256. Airflow выполняет `prepare → train → evaluate → validate → register → publish`. Только успешный Quality Gate допускает регистрацию и публикацию. FastAPI загружает модель при старте, а не из файлов образа. GitHub Actions выполняет тесты, реальный Quality Gate, проверку DAG и сборку образа; выпуск и rollback — вручную.

## Требования к окружению

- Linux или Linux-окружение в WSL2, например Ubuntu;
- Python 3.12, Git и uv (в проекте используется 0.13.10);
- доступ в интернет для первоначальной установки зависимостей, а при проверке контейнера — для загрузки базовых образов;
- CPU для обучения и inference; GPU не требуется;
- Docker — только для проверки контейнеризированного FastAPI.

Минимальные требования к RAM, количеству ядер CPU и дисковому пространству для текущего локального развёртывания не измерялись. При ограниченных ресурсах проверяйте компоненты последовательно, когда одновременная работа не требуется. Например, после завершения выпуска через DAG можно остановить Airflow и проверить FastAPI, оставив MLflow доступным для загрузки модели и сверки метрик. Во время запуска DAG с Tracking сервер MLflow должен работать.

## Локальное развёртывание

Основная инструкция рассчитана на Linux (в том числе Ubuntu в WSL2). Нативный запуск Airflow на Windows не поддерживается. Не требуется удалённый сервер, SSH-ключ, PAT или GitHub Secrets. Airflow и MLflow не требуют Docker.

### 1. Репозиторий и окружение ML

Клонируйте этот репозиторий и перейдите в его корень (`git clone <URL-репозитория> cpu-anomaly-mlops`, затем `cd cpu-anomaly-mlops`). Установите [uv](https://docs.astral.sh/uv/getting-started/installation/) (в проекте используется 0.13.10), затем Python 3.12 и зависимости проекта:

```bash
uv python install 3.12
uv sync --locked
test -e .env || cp .env.example .env   # существующий файл не перезаписывается
```

В новом `.env` задайте:

```dotenv
MLFLOW_TRACKING_URI=http://localhost:5000
MODEL_NAME=cpu-anomaly-detector
MODEL_ALIAS=champion
```

При использовании авторизованного тестового сервера обе переменные `MLFLOW_TRACKING_USERNAME` и `MLFLOW_TRACKING_PASSWORD` задаются вместе. Файл не добавляется в Git. Синтетические CSV и манифест eval уже находятся в репозитории; скачивать данные отдельно, приобретать датасет или предварительно обученную модель не нужно. Модель обучается на этих данных. [Состав и версионирование данных](docs/data.md). Убедитесь, что Git-дерево чистое перед запуском DAG.

### 2. MLflow 3.16.1

В отдельном терминале из корня репозитория:

```bash
mkdir -p .mlflow/artifacts
uv venv .mlflow/venv --python 3.12
uv pip install --python .mlflow/venv/bin/python 'mlflow==3.16.1'
.mlflow/venv/bin/mlflow server --host 127.0.0.1 --port 5000 \
  --backend-store-uri sqlite:///.mlflow/tracking.db \
  --artifacts-destination "$PWD/.mlflow/artifacts"
```

MLflow Server — постоянно работающий процесс: после успешного старта команда не должна завершаться. Оставьте этот терминал открытым. Если порт 5000 занят, задайте другой свободный порт через `--port` и укажите соответствующий URL в `MLFLOW_TRACKING_URI` в `.env` до запуска Airflow или FastAPI.

Откройте `http://localhost:5000` (или выбранный порт). В другом терминале создайте эксперимент один раз:

```bash
uv run --locked --env-file .env mlflow experiments create --experiment-name cpu-anomaly-detection
```

[Подключение и метаданные MLflow](docs/mlflow.md). SQLite и артефакты остаются в `.mlflow/` при перезапуске сервера.

### 3. Airflow 3.4.0

В отдельном терминале из корня репозитория установите Airflow независимо от `.venv`:

```bash
uv venv .airflow/venv --python 3.12
uv pip install --python .airflow/venv/bin/python 'apache-airflow==3.4.0' \
  --constraint https://raw.githubusercontent.com/apache/airflow/constraints-3.4.0/constraints-3.12.txt
export AIRFLOW_HOME="$PWD/.airflow"
export AIRFLOW__CORE__DAGS_FOLDER="$PWD/dags"
export AIRFLOW__CORE__LOAD_EXAMPLES=false
export AIRFLOW__API__HOST=127.0.0.1
export AIRFLOW__API__PORT=8080
# Файл .env должен быть совместим с синтаксисом Bash; значения с пробелами заключаются в кавычки.
set -a
source .env
set +a
source .airflow/venv/bin/activate
airflow standalone
```

Активация окружения Airflow добавляет его исполняемые файлы в `PATH`, чтобы `standalone` мог запускать дочерние процессы через команду `airflow`. `airflow standalone` — постоянно работающий процесс: после успешного запуска команда не должна завершаться. Оставьте терминал открытым. Если порт 8080 занят, измените `AIRFLOW__API__PORT` на другой свободный порт перед запуском.

Используется стандартный LocalDagBundle. Откройте UI Airflow по `http://127.0.0.1:8080` (или выбранному порту), войдите с данными, напечатанными `standalone`, снимите DAG `cpu_anomaly_pipeline` с паузы и нажмите **Trigger** без параметров. Дождитесь успешного выполнения задач. Проверьте MLflow: эксперимент, run с метриками eval, зарегистрированную модель и соответствующий alias. При отказе смотрите `quality-gate.json` и логи. [Порядок выпуска и rollback](docs/pipeline.md#ручной-запуск-и-rollback).

### 4. FastAPI и smoke-test

Сервис можно запустить в ML-окружении:

```bash
uv run --locked --env-file .env uvicorn app.main:app --no-access-log
```

Либо остановите этот процесс и проверьте контейнер на Linux с host networking, чтобы контейнер мог обращаться к локальному MLflow по `http://localhost:5000`:

```bash
docker build -t cpu-anomaly-service:local .
docker run -d --name cpu-anomaly-service --network host --env-file .env cpu-anomaly-service:local
```

Host networking предполагает Linux и общий сетевой стек хоста; при другом окружении этот пример не гарантирует доступ к `localhost` хоста. Не запускайте оба экземпляра FastAPI на одном порту. Проверьте `/health`, `/version` и `/predict` по [инструкции smoke-test](docs/service.md#smoke-test). Для загрузки новой версии перезапустите процесс или контейнер (`docker restart cpu-anomaly-service`).

После запуска сервиса выполните smoke-test:

```bash
uv run --locked python scripts/smoke_test.py
```

После выпуска или rollback используйте параметр
`--expected-version` для проверки ожидаемой версии модели.

### 5. Проверки

```bash
uv run --locked python -m pytest -q
```

- [Самостоятельное обучение и eval без Airflow и MLflow](docs/models.md#самостоятельное-обучение-и-оценка) — команды вызова существующих Python-функций проекта.
- Проверка DAG отдельно в установленном Airflow-окружении: `.airflow/venv/bin/python -B tests/check_airflow_dag.py`.
- [Запуск CI](docs/ci.md#запуск-ci) и [реальный Quality Gate](docs/ci.md#реальный-quality-gate) на отдельном временном сервере MLflow.
- [API-примеры и smoke-test](docs/service.md#smoke-test), [контракт HTTP API](docs/service.md#http-api).
- [Логи задач Airflow](docs/pipeline.md#логи-задач), [логи и метрики FastAPI, нагрузочная проверка](docs/monitoring.md#локальная-проверка). Вывод MLflow Server доступен в его терминале, а параметры и метрики run — в интерфейсе MLflow.

## Типичные ошибки запуска

| Проблема | Что проверить |
|---|---|
| MLflow недоступен | Работает ли сервер, правильно ли задан `MLFLOW_TRACKING_URI` (включая порт); смотрите вывод терминала MLflow. |
| Эксперимент не найден | Создан ли активный эксперимент `cpu-anomaly-detection` на выбранном сервере (см. [шаг 2](#2-mlflow-3161)). |
| Airflow не может запустить дочерние процессы | Активировано ли окружение `source .airflow/venv/bin/activate`; команда `command -v airflow` должна находить исполняемый файл в этом окружении. |
| Порт занят | Выберите свободный порт: `--port` для MLflow и локального Uvicorn, `AIRFLOW__API__PORT` для Airflow. Согласуйте URL, а для штатного Docker-запуска освободите порт 8000. |
| DAG не отображается | Проверьте `AIRFLOW_HOME`, `AIRFLOW__CORE__DAGS_FOLDER`, наличие `dags/cpu_anomaly_pipeline.py` и ошибки импорта (`airflow dags list-import-errors` из активированного окружения с теми же настройками Airflow). |
| `prepare` завершается ошибкой | Проверьте чистоту Git-дерева (`git status --short`), наличие CSV, манифеста, `params.yaml`, `quality_gate.yaml`, `uv.lock` и `.venv/bin/python`, доступность `git` и `uv`. После исправления создайте новый DAG Run, если предыдущий уже начал подготовку. |
| Quality Gate отклоняет модель | Изучите `quality-gate.json` в каталоге конкретного DAG Run (`artifacts/pipeline/<sha256-airflow-run-id>/`) и логи `validate`; при отказе повторной проверки — `publish.json` и логи `publish`. См. [Quality Gate](docs/pipeline.md#quality-gate). |
| FastAPI не загружает модель | Проверьте доступность MLflow, значения `MODEL_NAME` и `MODEL_ALIAS`, наличие соответствующей опубликованной версии со статусом `READY`; смотрите логи запуска. |

## Известные ограничения

- Обучение и оценка выполняются на синтетической телеметрии; качество на реальной промышленной нагрузке не подтверждено.
- Airflow запускается в Linux, включая WSL2; инструкция Docker с host networking рассчитана на Linux.
- Выпуск выполняется вручную через Airflow, rollback — переключением alias и перезапуском FastAPI.
- Отсутствие регрессии проверяется на фиксированном eval-наборе при сопоставимых версиях данных и манифеста сценариев.
- Результаты старых экспериментов с DVC-версиями данных не считаются автоматически сопоставимыми с новыми SHA-256-версиями.
- Исторические результаты серверных интеграционных проверок не подтверждают сквозной запуск локальной архитектуры, CI, Docker smoke-test, выпуск, rollback или воспроизводимость после чистого клонирования.

## Структура и документация

| Путь | Назначение |
|---|---|
| [src/](src/) | Обработка, признаки, обучение, оценка, inference и выпуск |
| [app/](app/) | FastAPI, загрузка модели и HTTP API |
| [tests/](tests/), [scripts/](scripts/) | Тесты, Quality Gate CI, нагрузка |
| [notebooks/](notebooks/) | Исследование и сравнение моделей |
| [data/](data/), [eval/](eval/) | Версионируемые CSV и манифест eval |
| [dags/](dags/) | Локальный TaskFlow DAG |
| [docs/](docs/) | Документация и исторические результаты |

- [Данные](docs/data.md), [модели](docs/models.md), [MLflow](docs/mlflow.md).
- [Конвейер выпуска и rollback](docs/pipeline.md), [FastAPI](docs/service.md), [CI](docs/ci.md), [мониторинг](docs/monitoring.md).

Исторические результаты экспериментов и релизов по тегам получены на предыдущей серверной архитектуре; они сохранены в документации, но не являются инструкцией текущего запуска.
