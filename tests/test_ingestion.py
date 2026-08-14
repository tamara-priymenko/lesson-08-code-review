"""Тесты для src.data.ingestion (load_data)."""

import pandas as pd
import pytest

from src.data.ingestion import load_data


@pytest.fixture
def sample_csv(tmp_path):
    """Создаёт временный CSV-файл вместо использования реальных данных проекта."""
    csv_path = tmp_path / "sample.csv"
    df = pd.DataFrame(
        {
            "pickup_datetime": ["2023-01-01 10:00:00", "2023-01-02 11:00:00"],
            "fare_amount": [10.5, 12.0],
        }
    )
    df.to_csv(csv_path, index=False)
    return csv_path


def test_load_data_returns_dataframe(sample_csv):
    df = load_data(sample_csv)
    assert isinstance(df, pd.DataFrame)
    assert not df.empty
    assert list(df.columns) == ["pickup_datetime", "fare_amount"]


def test_load_data_raises_on_missing_file(tmp_path):
    missing_path = tmp_path / "does_not_exist.csv"
    with pytest.raises(FileNotFoundError):
        load_data(missing_path)
