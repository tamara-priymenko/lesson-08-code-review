"""Загрузка сырых данных."""

import pandas as pd


def load_data(path: str) -> pd.DataFrame:
    """Загружает данные из CSV-файла.

    Args:
        path: путь к CSV-файлу.

    Returns:
        DataFrame с сырыми данными.
    """
    return pd.read_csv(path)
