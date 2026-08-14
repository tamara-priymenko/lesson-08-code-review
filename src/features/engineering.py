"""Генерация признаков на основе даты и времени поездки."""

import pandas as pd


def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    """Добавляет признаки часа и дня недели на основе pickup_datetime.

    Работает с копией входного DataFrame, чтобы не изменять исходные данные
    (защита от побочных эффектов в других частях пайплайна).

    Args:
        df: исходный DataFrame с колонкой 'pickup_datetime'.

    Returns:
        Новый DataFrame с добавленными колонками 'hour', 'day_of_week'
        и без исходной колонки 'pickup_datetime'.
    """
    df = df.copy()
    df["pickup_datetime"] = pd.to_datetime(df["pickup_datetime"])
    df["hour"] = df["pickup_datetime"].dt.hour
    df["day_of_week"] = df["pickup_datetime"].dt.dayofweek
    return df.drop("pickup_datetime", axis=1)
