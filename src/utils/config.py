"""Загрузка и доступ к конфигурации проекта."""

import json
from pathlib import Path
from typing import Any, cast

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def load_config(config_path: Path = PROJECT_ROOT / "config.json") -> dict[str, Any]:
    """Загружает конфигурацию проекта из JSON-файла.

    Все пути, гиперпараметры и настройки валидации хранятся в config.json,
    чтобы их можно было менять без правки кода.

    Args:
        config_path: путь к файлу конфигурации.

    Returns:
        Словарь с конфигурацией.
    """
    with open(config_path, encoding="utf-8") as f:
        return cast(dict[str, Any], json.load(f))
