# CPU Anomaly Detection — MLOps
Итоговый проект по курсу "Жизненный цикл моделей машинного обучения"

НИУ ВШЭ, 2026

[Паспорт проекта](project_passport.md)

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

## Структура проекта

```text
cpu-anomaly-mlops/
├── app/                    # REST API и загрузка опубликованной модели
├── src/                    # Подготовка данных, обучение, оценка и выпуск модели
├── dags/                   # DAG Airflow
├── data/                   # Обучающие, валидационные и оценочные данные
├── eval/                   # Описание проверочных сценариев
├── scripts/                # Проверка качества, smoke-test и нагрузочное тестирование
├── tests/                  # Автоматические тесты
├── evidence/               # Подтверждающие материалы
├── .github/workflows/      # Конфигурация CI
├── .env.example            # Шаблон переменных окружения
├── params.yaml             # Конфигурация модели
├── quality_gate.yaml       # Условия допуска модели к публикации
├── pyproject.toml          # Конфигурация проекта и зависимости
├── uv.lock                 # Зафиксированные версии зависимостей
├── Dockerfile              # Конфигурация Docker-образа
├── project_passport.md     # Паспорт проекта
└── README.md               # Описание проекта и инструкции по запуску
```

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

## Установка MLflow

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

## Установка Airflow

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


## Оценка качества

Оценка качества выполняется автоматически на этапе `evaluate` в Airflow. Результаты сохраняются в MLflow и в директории артефактов соответствующего запуска пайплайна.

Для самостоятельного обучения и оценки без Airflow и MLflow:

```bash
uv run --locked python -c "from src.train import train; train()"
uv run --locked python -c "from src.evaluate import evaluate; evaluate(dataset_path='data/eval.csv')"
```

Результаты сохраняются в `artifacts/model.joblib` и `artifacts/metrics.json`.

Основная метрика качества — F1. Условия допуска модели к публикации определяются в `quality_gate.yaml`.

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

## API

| Метод | Маршрут | Назначение |
|---|---|---|
| GET | `/health` | Проверка готовности сервиса |
| GET | `/version` | Информация о загруженной версии модели |
| POST | `/predict` | Обнаружение аномалий |

Пример корректного запроса к `/predict`:

```json
{
  "telemetry": [
    {"timestamp": "2026-01-12T00:00:00Z", "cpu_utilization": 0.0},
    {"timestamp": "2026-01-12T00:01:00Z", "cpu_utilization": 10.0},
    {"timestamp": "2026-01-12T00:02:00Z", "cpu_utilization": 20.0},
    {"timestamp": "2026-01-12T00:03:00Z", "cpu_utilization": 30.0},
    {"timestamp": "2026-01-12T00:04:00Z", "cpu_utilization": 40.0},
    {"timestamp": "2026-01-12T00:05:00Z", "cpu_utilization": 50.0}
  ]
}
```

Первые пять наблюдений используются для накопления истории. Сервис возвращает предсказания для последующих наблюдений, идентификатор запроса, версию модели и время обработки.

Пример некорректного запроса:

```json
{
  "telemetry": []
}
```

Сервис возвращает HTTP 422 без вызова модели.

Запросы можно выполнить через Swagger UI: `http://localhost:8000/docs`.

## Тестирование

Запуск автоматических тестов:

```bash
uv run --locked python -m pytest -q
```

Проверка работающего сервиса:

```bash
uv run --locked python scripts/smoke_test.py
```

Для проверки конкретной версии модели можно дополнительно указать `--expected-version`.

## CI

Workflow GitHub Actions запускается автоматически при push или pull request в ветку `main`, а также вручную через вкладку Actions.

Выполняются следующие проверки:

- автоматические тесты;
- обучение, оценка и Quality Gate;
- проверка DAG Airflow;
- сборка Docker-образа.

CI не выполняет публикацию модели.

## Логирование и мониторинг

Сервис записывает структурированные логи запросов в stdout. В логах фиксируются идентификатор запроса, маршрут, HTTP-статус, версия модели, время обработки, время inference и количество наблюдений, если соответствующие данные доступны.

При запуске в Docker:

```bash
docker logs cpu-anomaly-service
```

Сохранение логов:

```bash
docker logs cpu-anomaly-service > artifacts/service.log 2>&1
```

Нагрузочное тестирование работающего сервиса:

```bash
uv run --locked python scripts/load_test.py \
  --output artifacts/load-results.json
```

Для дополнительного измерения потребления CPU и памяти контейнера:

```bash
uv run --locked python scripts/load_test.py \
  --container "$(docker inspect --format '{{.Id}}' cpu-anomaly-service)" \
  --output artifacts/load-results.json
```

Отчёт содержит задержки запросов, пропускную способность, количество ошибок и, при запуске с параметром `--container`, измеренные показатели CPU и памяти.

## Обновление модели и rollback

Для выпуска новой модели изменить конфигурацию в `params.yaml`, закоммитить изменения и запустить DAG в Airflow.

После успешной публикации перезапустить FastAPI. При запуске в Docker:

```bash
docker restart cpu-anomaly-service
```

Для возврата к предыдущей версии:

1. В MLflow Model Registry назначить предыдущей рабочей версии алиас, указанный в `MODEL_ALIAS`.
2. Перезапустить сервис.
3. Выполнить smoke-test с указанием ожидаемой версии модели.

## Типичные сбои

| Проблема | Решение |
|---|---|
| Пайплайн сообщает о незакоммиченных изменениях | Закоммитить изменения и запустить новый DAG Run |
| MLflow недоступен | Проверить запуск сервера и `MLFLOW_TRACKING_URI` |
| Эксперимент не найден | Создать эксперимент с именем из `MLFLOW_EXPERIMENT_NAME` |
| Выпуск заблокирован Quality Gate | Проверить метрики и отчёт `quality-gate.json` |
| FastAPI не может загрузить модель | Проверить наличие зарегистрированной модели и назначенного алиаса |
| Сервис продолжает использовать предыдущую версию | Перезапустить сервис |
| Порт 8000 занят | Остановить другой экземпляр сервиса |

## Известные ограничения

- Качество модели оценено только на синтетических данных.
- Анализ ограничен временными рядами загрузки CPU.
- При обработке больших входных рядов и параллельных запросов возрастает задержка ответа.
- Сервис предназначен для локального использования.
