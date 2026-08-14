"""Настройка логирования для всех модулей проекта."""

import logging
from pathlib import Path


def setup_logger(name: str, log_path: str = "logs/app.log") -> logging.Logger:
    """Создаёт и настраивает логгер, пишущий одновременно в файл и в консоль.

    Args:
        name: имя логгера (обычно __name__ вызывающего модуля).
        log_path: путь к лог-файлу. Директория будет создана, если её нет.

    Returns:
        Настроенный экземпляр logging.Logger.
    """
    log_file = Path(log_path)
    log_file.parent.mkdir(parents=True, exist_ok=True)

    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)

    if logger.handlers:
        return logger

    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")

    file_handler = logging.FileHandler(log_file, encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    return logger
