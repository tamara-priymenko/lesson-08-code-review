"""Тесты для src.data.preprocessing (split_data)."""

import pandas as pd
import pytest

from src.data.preprocessing import split_data


@pytest.fixture
def sample_df():
    """Синтетический DataFrame с числовыми признаками и таргетом."""
    return pd.DataFrame(
        {
            "hour": range(20),
            "day_of_week": [i % 7 for i in range(20)],
            "fare_amount": [10.0 + i for i in range(20)],
        }
    )


def test_split_data_shapes(sample_df):
    x_train, x_test, y_train, _y_test = split_data(
        sample_df, target_column="fare_amount", test_size=0.25, random_state=42
    )
    assert len(x_train) == 15
    assert len(x_test) == 5
    assert "fare_amount" not in x_train.columns
    assert len(y_train) == len(x_train)


def test_split_data_is_reproducible(sample_df):
    result_1 = split_data(sample_df, target_column="fare_amount", random_state=42)
    result_2 = split_data(sample_df, target_column="fare_amount", random_state=42)
    pd.testing.assert_frame_equal(result_1[0], result_2[0])
