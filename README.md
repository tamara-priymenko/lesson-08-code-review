# Предсказание стоимости поездки в сервисе такси

ML-пайплайн для предсказания стоимости поездки

## Структура проекта

```
taxi-fare-prediction/
├── config.json # пути, гиперпараметры, настройки валидации
├── pyproject.toml # зависимости, настройки ruff/mypy/pytest
├── data/
│   ├── raw/ # исходные данные (uber.csv), не хранится в git
│   └── processed/ # промежуточные артефакты обработки
├── src/
│   ├── data/
│   │   ├── ingestion.py # load_data - загрузка CSV
│   │   ├── preprocessing.py # split_data - train/test split
│   │   └── validation.py # validate_data - проверка обязательных колонок и пропусков
│   ├── features/
│   │   └── engineering.py # add_time_features - час/день недели из pickup_datetime
│   ├── models/
│   │   ├── training.py # TaxiFareModel - обёртка над GradientBoostingRegressor
│   │   └── evaluation.py # evaluate_model, save_metrics - метрика качества и артефакт метрик
│   └── utils/
│       ├── config.py # load_config - чтение config.json
│       └── logger.py # setup_logger - логирование в файл и консоль
├── scripts/
│   ├── train.py # полный пайплайн обучения
│   └── predict.py # инференс на новых данных
├── models/ # сохранённая модель (model.joblib) и метрики (metrics.json)
├── logs/ # логи запусков (app.log)
└── tests/ # тесты pytest для каждого модуля
```

## Установка

Через [uv](https://docs.astral.sh/uv/):

```bash
uv sync
```

## Данные

Положите файл с данными по пути, указанному в `config.json`.
Обязательные колонки задаются в `data.required_columns`.

Прочие нечисловые колонки и строки с пропусками в признаках
исключаются автоматически на этапе обучения - пишутся в лог `logs/app.log`.

## Обучение

```bash
uv run python scripts/train.py
```

Пайплайн:
загрузка данных > валидация > генерация признаков (`hour`, `day_of_week`) >
очистка от пропусков > train/test split > обучение >
оценка метрики качества > сохранение модели и метрик.

Результат:
- `models/model.joblib` - обученная модель
- `models/metrics.json` - метрика качества, список фичей и параметры запуска
- `logs/app.log` - лог выполнения

## Предсказание

```bash
uv run python scripts/predict.py <путь_к_csv_с_данными>
```

Файл может как содержать `fare_amount`, так и не содержать - колонка
игнорируется. Признаки автоматически приводятся к тому же набору и порядку
колонок, на которых обучалась модель (см. `feature_columns` в
`models/metrics.json`).

## Разработка

Проверка стиля и типов:

```bash
uv run pre-commit install # ставит хук на pre-commit
uv run pre-commit install --hook-type pre-push # ставит хук на pre-push (для pytest)
uv run ruff check . # линтер
uv run ruff format . # автоформатирование
uv run mypy src scripts # проверка типов
```

Тесты:

```bash
uv run pytest tests/ -v
```

## Конфигурация

Все пути, гиперпараметры и random_state в `config.json`
