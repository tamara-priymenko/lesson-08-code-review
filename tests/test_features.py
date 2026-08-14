"""Тесты для src.features.engineering (add_time_features)."""

import pandas as pd

from src.features.engineering import add_time_features


def test_add_time_features_creates_expected_columns():
    df = pd.DataFrame({"pickup_datetime": ["2023-06-15 14:30:00"], "fare_amount": [10.0]})
    result = add_time_features(df)

    assert "hour" in result.columns
    assert "day_of_week" in result.columns
    assert "pickup_datetime" not in result.columns
    assert result.loc[0, "hour"] == 14
    assert result.loc[0, "day_of_week"] == 3


def test_add_time_features_does_not_mutate_input():
    df = pd.DataFrame({"pickup_datetime": ["2023-06-15 14:30:00"], "fare_amount": [10.0]})
    df_copy = df.copy()

    add_time_features(df)

    pd.testing.assert_frame_equal(df, df_copy)
