"""Валидация входных данных перед обучением/инференсом."""

import pandas as pd


class DataValidationError(Exception):
    """Выбрасывается, если данные не прошли валидацию."""


def validate_data(df: pd.DataFrame, required_columns: list[str]) -> None:
    """Проверяет DataFrame на соответствие базовым требованиям качества.

    Args:
        df: проверяемый DataFrame.
        required_columns: список колонок, которые обязательно должны
            присутствовать в данных и не содержать пропусков.

    Raises:
        DataValidationError: если данные не прошли одну из проверок.
    """
    if df.empty:
        raise DataValidationError("Данные пусты")

    missing_columns = set(required_columns) - set(df.columns)
    if missing_columns:
        raise DataValidationError(f"Отсутствуют колонки: {missing_columns}")

    for column in required_columns:
        if df[column].isna().any():
            raise DataValidationError(f"В колонке '{column}' есть пропуски")
