"""Оценка качества модели и сохранение метрик как артефакта."""

import json
from pathlib import Path
from typing import Any, cast

import pandas as pd

from src.models.training import TaxiFareModel


def evaluate_model(model: TaxiFareModel, x_test: pd.DataFrame, y_test: pd.Series) -> float:
    """Считает метрику качества (коэффициент детерминации) модели на тестовой выборке.

    Args:
        model: обученная модель.
        x_test: признаки тестовой выборки.
        y_test: истинные значения таргета тестовой выборки.

    Returns:
        Значение метрики качества.
    """
    return cast(float, model.model.score(x_test, y_test))


def save_metrics(score: float, metrics_path: str, run_metadata: dict[str, Any] | None = None) -> None:
    """Сохраняет метрику вместе с метаданными запуска в JSON-артефакт.

    Метаданные (путь к данным, random_state, список фичей и т. д.) сохраняются
    рядом с метрикой, чтобы результат можно было воспроизвести.

    Args:
        score: значение метрики качества.
        metrics_path: путь для сохранения JSON-файла.
        run_metadata: дополнительная информация о запуске.
    """
    path = Path(metrics_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    artifact = {
        "r2_score": score,
        "run_metadata": run_metadata or {},
    }

    with open(path, "w", encoding="utf-8") as f:
        json.dump(artifact, f, ensure_ascii=False, indent=2)
