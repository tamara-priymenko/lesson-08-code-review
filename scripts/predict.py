"""Скрипт инференса: применяет сохранённую модель к новым данным.

Переиспользует модули ingestion и features, которыми пользуется train.py,
чтобы избежать рассинхронизации логики между обучением и предсказанием.

Запуск из корня проекта:
    python scripts/predict.py <путь_к_csv_с_данными>
"""

import json
import sys
from pathlib import Path

import joblib

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.ingestion import load_data
from src.features.engineering import add_time_features
from src.utils.config import load_config


def main(input_path: str) -> None:
    """Загружает данные, применяет модель и печатает предсказания.

    Args:
        input_path: путь к CSV-файлу с данными для предсказания. Файл может
            (но не обязан) содержать целевую колонку - она будет проигнорирована.
    """
    config = load_config()
    raw_data = load_data(input_path)
    processed_data = add_time_features(raw_data)

    with open(config["artifacts"]["metrics_path"], encoding="utf-8") as f:
        feature_columns = json.load(f)["run_metadata"]["feature_columns"]
    processed_data = processed_data[feature_columns]

    n_before = len(processed_data)
    processed_data = processed_data.dropna()
    n_dropped = n_before - len(processed_data)
    if n_dropped:
        print(f"Пропущено {n_dropped} строк с NaN в признаках - предсказание для них не выполнено")

    model = joblib.load(config["artifacts"]["model_path"])
    predictions = model.predict(processed_data)

    print(predictions)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Использование: python scripts/predict.py <путь_к_csv_с_данными>")
        sys.exit(1)
    main(sys.argv[1])
