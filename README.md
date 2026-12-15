# CPU Anomaly Detection — MLOps
Итоговый проект по курсу "Жизненный цикл ML и LLM моделей"

НИУ ВШЭ, 2026

## Задача и пользователь

Задача проекта — обнаружение аномалий во временных рядах загрузки CPU сервера с помощью модели машинного обучения.

На вход модель получает ряд измерений загрузки CPU с минутным интервалом, на выходе — вероятность аномалии и бинарное предсказание для каждого наблюдения, для которого накоплено достаточно истории.

Целевой пользователь — DevOps/SRE-инженер. Сервис предназначен для выявления аномального поведения сервера и используется как вспомогательный инструмент при диагностике инцидентов.

Определение причин аномалий и автоматическое устранение инцидентов выходят за рамки проекта.

## Выбранный путь

Вариант В — небольшая ML-модель.

В проекте используется Random Forest из библиотеки scikit-learn. Обучение, оценка и inference выполняются на CPU и не требуют GPU, платных API или доступа к внешним модельным сервисам.

## Архитектура

```mermaid
flowchart TD
    Git["Git: код, данные, конфигурация"]

    subgraph Pipeline["Airflow — обучение и выпуск"]
        Prepare["Подготовка"] --> Train["Обучение"]
        Train --> Evaluate["Оценка"]
        Evaluate --> Gate{"Quality Gate"}
        Gate -->|PASS| Register["Регистрация"]
        Register --> Publish["Публикация"]
        Gate -->|FAIL| Stop["Выпуск заблокирован"]
    end

    subgraph MLflow
        Tracking["Experiment Tracking"]
        Registry["Model Registry"]
    end

    subgraph Serving["Docker"]
        API["FastAPI"]
    end

    subgraph CI["GitHub Actions"]
        Tests["Автоматические тесты"]
        Quality["Проверка качества"]
        DAG["Проверка DAG"]
        Build["Сборка Docker-образа"]
    end

    Git --> Prepare
    Git --> CI
    Train --> Tracking
    Evaluate --> Tracking
    Tracking --> Gate
    Publish --> Registry
    Registry -->|champion| API
    API <-->|HTTP| User["Пользователь"]
    API --> Logs["Логи запросов"]
```

| Компонент | Назначение |
|---|---|
| Git | Версионирование кода, данных и конфигурации |
| uv | Управление Python-окружением и зависимостями |
| scikit-learn | Обучение и применение модели |
| MLflow | Хранение экспериментов, метрик, артефактов и версий моделей |
| Airflow | Оркестрация обучения, оценки и выпуска модели |
| Quality Gate | Проверка качества и блокировка неудачных версий |
| FastAPI | Предоставление предсказаний через HTTP API |
| Docker | Контейнеризация сервиса |
| GitHub Actions | Автоматическое тестирование, проверка качества и сборка образа |

Пайплайн запускается вручную через Airflow. После успешного прохождения Quality Gate модель регистрируется в MLflow и получает alias `champion`. FastAPI загружает опубликованную версию при запуске. Для обновления модели или отката используется переключение alias и перезапуск сервиса.

## Требования к компьютеру

- Linux (например, Ubuntu) или WSL2.
- Python 3.12.
- Git.
- uv 0.13.10.
- Docker для контейнеризированного запуска сервиса.
- Доступ в интернет для установки зависимостей.

GPU и платные сервисы не требуются. При ограниченных вычислительных ресурсах компоненты можно запускать последовательно.

## Установка

Клонировать репозиторий и установить зависимости:

```bash
git clone https://github.com/catherinemedvedeff/cpu-anomaly-mlops.git
cd cpu-anomaly-mlops
uv sync --locked
```

Все последующие команды выполняются из корня репозитория.

## Данные и модель

В проекте используется синтетическая размеченная телеметрия загрузки CPU.

| Файл | Назначение |
|---|---|
| `data/train.csv` | Обучение модели |
| `data/validation.csv` | Подбор модели и параметров |
| `data/eval.csv` | Оценка и сравнение версий модели |
| `eval/scenarios.json` | Описание проверочных сценариев |

Данные включены в репозиторий. Их версии фиксируются с помощью Git и SHA-256. Модель обучается с нуля, скачивание дополнительных данных или предобученных моделей не требуется.

## Установка MLflow (при необходимости)

MLflow 3.16.1 устанавливается в отдельное виртуальное окружение внутри проекта:

```bash
mkdir -p .mlflow/artifacts # из корня проекта
uv venv .mlflow/venv --python 3.12
uv pip install --python .mlflow/venv/bin/python 'mlflow==3.16.1'
```

Запустить сервер:

```bash
.mlflow/venv/bin/mlflow server \
  --host 127.0.0.1 \
  --port 5000 \
  --backend-store-uri sqlite:///.mlflow/tracking.db \
  --artifacts-destination "$PWD/.mlflow/artifacts"
```

Веб-интерфейс доступен по адресу `http://localhost:5000`.

Метаданные экспериментов и версии моделей хранятся в SQLite, артефакты — в `.mlflow/artifacts/`.

Сервер необходимо оставить запущенным. Последующие команды выполняются в другом терминале.

## Настройка окружения

Создать файл `.env`:

```bash
cp .env.example .env
```

Указать параметры подключения к MLflow (пример):

```dotenv
MLFLOW_TRACKING_URI=http://localhost:5000
MODEL_NAME=cpu-anomaly-detector
MODEL_ALIAS=champion
MLFLOW_EXPERIMENT_NAME=cpu-anomaly-detection
```

| Переменная | Назначение |
|---|---|
| `MLFLOW_TRACKING_URI` | Адрес сервера MLflow |
| `MLFLOW_EXPERIMENT_NAME` | Имя эксперимента в MLflow |
| `MODEL_NAME` | Имя модели в Model Registry |
| `MODEL_ALIAS` | Алиас опубликованной версии модели |

Модель и алиас создаются автоматически при успешном выпуске.

Создать эксперимент в MLflow:

```bash
uv run --locked --env-file .env sh -c \
  'mlflow experiments create --experiment-name "$MLFLOW_EXPERIMENT_NAME"'
```
Или в интерфейсе MLflow (http://localhost:5000 при установке по инструкции выше):
1. Открыть раздел *Experiments*.
2. Нажать *Create experiment*.
3. Указать имя (должно совпадать с `MLFLOW_EXPERIMENT_NAME` в `.env`).
4. Оставить расположение артефактов по умолчанию.
5. Нажать *Create*.

Эксперимент создаётся один раз.

## Установка Airflow (при необходимости)

Airflow 3.4.0 устанавливается в отдельное виртуальное окружение:

```bash
uv venv .airflow/venv --python 3.12
uv pip install --python .airflow/venv/bin/python \
  'apache-airflow==3.4.0' \
  --constraint https://raw.githubusercontent.com/apache/airflow/constraints-3.4.0/constraints-3.12.txt
```

Настроить окружение:

```bash
export AIRFLOW_HOME="$PWD/.airflow"
export AIRFLOW__CORE__DAGS_FOLDER="$PWD/dags"
export AIRFLOW__CORE__LOAD_EXAMPLES=false
export AIRFLOW__API__HOST=127.0.0.1
export AIRFLOW__API__PORT=8080

set -a
source .env
set +a

source .airflow/venv/bin/activate
```

Запустить Airflow:

```bash
airflow standalone
```

Веб-интерфейс доступен по адресу `http://localhost:8080`. Данные для входа предоставляются при запуске Airflow.

## Запуск ML-пайплайна

Перед запуском пайплайна необходимо убедиться, что все изменения в репозитории закоммичены. Это обеспечивает воспроизводимость экспериментов и их привязку к конкретной версии кода.

Конфигурация обучаемой модели задаётся в `params.yaml`, условия выпуска — в `quality_gate.yaml`.

В интерфейсе Airflow открыть DAG `cpu_anomaly_pipeline`, снять его с паузы и запустить через Trigger.

Пайплайн выполняет следующие этапы:

```text
prepare → train → evaluate → validate → register → publish
```

При успешном прохождении Quality Gate зарегистрированной версии модели назначается указанный в `.env` алиас.

Результаты эксперимента доступны в MLflow, результаты этапов пайплайна — в `artifacts/pipeline/`.

## Запуск FastAPI

После успешной публикации модели запустить сервис в отдельном терминале:

```bash
uv run --locked --env-file .env uvicorn app.main:app \
  --host 127.0.0.1 \
  --port 8000 \
  --no-access-log
```

Сервис доступен по адресу `http://localhost:8000`, интерактивная документация API — `http://localhost:8000/docs`.

### Запуск в Docker

В качестве альтернативы локальному запуску собрать и запустить контейнер:

```bash
docker build -t cpu-anomaly-service:local .
```

```bash
docker run -d \
  --name cpu-anomaly-service \
  --network host \
  --env-file .env \
  cpu-anomaly-service:local \
  python -m uvicorn app.main:app \
  --host 127.0.0.1 \
  --port 8000 \
  --workers 1 \
  --no-access-log
```

Режим `--network host` позволяет контейнеру обращаться к локальному серверу MLflow.

Не следует одновременно запускать локальный FastAPI и контейнер на одном порту.