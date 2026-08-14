"""Обучение модели предсказания стоимости поездки."""

from typing import cast

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor


class TaxiFareModel:
    """Обёртка над GradientBoostingRegressor для задачи предсказания fare_amount."""

    def __init__(self, random_state: int | None = None) -> None:
        """Инициализирует модель.

        Args:
            random_state: seed для воспроизводимости обучения.
        """
        self.model = GradientBoostingRegressor(random_state=random_state)

    def fit(self, x: pd.DataFrame, y: pd.Series) -> None:
        """Обучает модель на переданных данных.

        Args:
            x: признаки обучающей выборки.
            y: целевая переменная обучающей выборки.
        """
        self.model.fit(x, y)

    def predict(self, x: pd.DataFrame) -> np.ndarray:
        """Возвращает предсказания модели для переданных признаков.

        Args:
            x: признаки, для которых нужно получить предсказание.

        Returns:
            Массив предсказанных значений fare_amount.
        """
        return cast(np.ndarray, self.model.predict(x))
