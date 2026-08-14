"""Скрипт обучения модели.

Последовательно запускает весь пайплайн: загрузка данных -> валидация ->
генерация признаков -> очистка от пропусков -> разбиение на train/test ->
обучение модели -> оценка качества -> сохранение модели и метрик.

Запуск из корня проекта:
    python scripts/train.py
"""

import sys
from pathlib import Path

import joblib

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.ingestion import load_data
from src.data.preprocessing import split_data
from src.data.validation import DataValidationError, validate_data
from src.features.engineering import add_time_features
from src.models.evaluation import evaluate_model, save_metrics
from src.models.training import TaxiFareModel
from src.utils.config import load_config
from src.utils.logger import setup_logger


def main() -> None:
    """Запускает полный цикл обучения модели и сохраняет артефакты."""
    config = load_config()
    logger = setup_logger(__name__, log_path=config["logging"]["log_path"])

    data_path = config["data"]["raw_path"]

    try:
        logger.info("Загрузка данных: %s", data_path)
        raw_data = load_data(data_path)

        logger.info("Валидация данных")
        validate_data(raw_data, required_columns=config["data"]["required_columns"])

        processed_data = add_time_features(raw_data)

        n_before = len(processed_data)
        processed_data = processed_data.dropna()
        n_dropped = n_before - len(processed_data)
        if n_dropped:
            logger.warning("Отброшено %d строк с пропусками в признаках", n_dropped)

        x_train, x_test, y_train, y_test = split_data(
            processed_data,
            target_column=config["data"]["target_column"],
            test_size=config["data"]["test_size"],
            random_state=config["data"]["random_state"],
        )

        logger.info("Обучение модели")
        model = TaxiFareModel(random_state=config["model"]["random_state"])
        model.fit(x_train, y_train)

        score = evaluate_model(model, x_test, y_test)
        logger.info("Метрика качества: %.2f", score)
        print(f"Метрика качества: {score:.2f}")

        model_path = config["artifacts"]["model_path"]
        Path(model_path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(model.model, model_path)
        logger.info("Модель сохранена: %s", model_path)

        save_metrics(
            score,
            metrics_path=config["artifacts"]["metrics_path"],
            run_metadata={
                "data_path": data_path,
                "test_size": config["data"]["test_size"],
                "random_state": config["data"]["random_state"],
                "feature_columns": list(x_train.columns),
            },
        )

    except DataValidationError:
        logger.exception("Данные не прошли валидацию")
        raise
    except FileNotFoundError:
        logger.exception("Файл с данными не найден")
        raise


if __name__ == "__main__":
    main()
