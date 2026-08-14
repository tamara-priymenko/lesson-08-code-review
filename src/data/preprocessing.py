"""Разбиение данных на обучающую и тестовую выборки."""

import logging
from typing import cast

import pandas as pd
from sklearn.model_selection import train_test_split

logger = logging.getLogger(__name__)


def split_data(
    data: pd.DataFrame,
    target_column: str = "fare_amount",
    test_size: float = 0.2,
    random_state: int | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Разбивает данные на признаки/таргет и train/test выборки.

    Args:
        data: исходный DataFrame с признаками и таргетом.
        target_column: название колонки с целевой переменной.
        test_size: доля тестовой выборки.
        random_state: seed для воспроизводимости разбиения.

    Returns:
        Кортеж (X_train, X_test, y_train, y_test).
    """
    features = data.drop(target_column, axis=1)
    target = data[target_column]

    non_numeric_columns = features.select_dtypes(exclude="number").columns.tolist()
    if non_numeric_columns:
        logger.warning("Исключены нечисловые колонки из признаков: %s", non_numeric_columns)
        features = features.drop(columns=non_numeric_columns)

    result = train_test_split(features, target, test_size=test_size, random_state=random_state)
    return cast(tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series], tuple(result))
