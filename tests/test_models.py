"""Тесты для src.models.training (TaxiFareModel) и src.models.evaluation."""

import json

import numpy as np
import pandas as pd
import pytest

from src.models.evaluation import evaluate_model, save_metrics
from src.models.training import TaxiFareModel


@pytest.fixture
def sample_data():
    """Синтетические признаки и таргет с линейной зависимостью для быстрого обучения."""
    rng = np.random.default_rng(seed=42)
    x = pd.DataFrame(
        {
            "hour": rng.integers(0, 24, 50),
            "day_of_week": rng.integers(0, 7, 50),
        }
    )
    y = pd.Series(x["hour"] * 1.5 + x["day_of_week"] * 0.5 + 5, name="fare_amount")
    return x, y


def test_model_fit_predict(sample_data):
    x, y = sample_data
    model = TaxiFareModel(random_state=42)
    model.fit(x, y)
    predictions = model.predict(x)
    assert len(predictions) == len(x)


def test_model_is_reproducible_with_same_seed(sample_data):
    x, y = sample_data
    model_1 = TaxiFareModel(random_state=42)
    model_1.fit(x, y)
    model_2 = TaxiFareModel(random_state=42)
    model_2.fit(x, y)
    np.testing.assert_array_equal(model_1.predict(x), model_2.predict(x))


def test_evaluate_model_returns_score(sample_data):
    x, y = sample_data
    model = TaxiFareModel(random_state=42)
    model.fit(x, y)
    score = evaluate_model(model, x, y)
    assert isinstance(score, float)


def test_save_metrics_writes_valid_json(tmp_path):
    metrics_path = tmp_path / "metrics.json"
    save_metrics(
        score=0.85,
        metrics_path=str(metrics_path),
        run_metadata={"random_state": 42},
    )

    assert metrics_path.exists()
    with open(metrics_path, encoding="utf-8") as f:
        data = json.load(f)

    assert data["r2_score"] == 0.85
    assert data["run_metadata"]["random_state"] == 42
