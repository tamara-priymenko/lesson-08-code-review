"""Тесты для src.data.validation (validate_data)."""

import numpy as np
import pandas as pd
import pytest

from src.data.validation import DataValidationError, validate_data


def make_df(n=20, missing_col=None, with_nan=False):
    """Собирает синтетический DataFrame для проверки сценариев валидации."""
    df = pd.DataFrame(
        {
            "pickup_datetime": pd.date_range("2023-01-01", periods=n, freq="h"),
            "fare_amount": np.linspace(5, 25, n),
        }
    )
    if with_nan:
        df.loc[0, "fare_amount"] = np.nan
    if missing_col:
        df = df.drop(columns=[missing_col])
    return df


def test_validate_data_passes_on_valid_data():
    df = make_df()
    validate_data(df, required_columns=["pickup_datetime", "fare_amount"])


def test_validate_data_raises_on_empty_dataframe():
    with pytest.raises(DataValidationError, match="пуст"):
        validate_data(pd.DataFrame(), required_columns=["fare_amount"])


@pytest.mark.parametrize("missing_col", ["pickup_datetime", "fare_amount"])
def test_validate_data_raises_on_missing_column(missing_col):
    df = make_df(missing_col=missing_col)
    with pytest.raises(DataValidationError, match="Отсутствуют колонки"):
        validate_data(df, required_columns=["pickup_datetime", "fare_amount"])


def test_validate_data_raises_on_missing_values():
    df = make_df(with_nan=True)
    with pytest.raises(DataValidationError, match="пропуски"):
        validate_data(df, required_columns=["pickup_datetime", "fare_amount"])
