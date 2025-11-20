import logging
import os
from logging.handlers import TimedRotatingFileHandler

from app.core import APP_LOGS_DEFAULT

_app_logger = None


def setup_app_logger(log_file='app.log', log_dir=APP_LOGS_DEFAULT, logger_name='app'):
    global _app_logger

    if _app_logger is not None:
        return _app_logger

    if not os.path.exists(log_dir):
        os.makedirs(log_dir)

    log_path = os.path.join(log_dir, log_file)

    file_handler = TimedRotatingFileHandler(
        filename=log_path,
        when='midnight',
        interval=1,
        backupCount=3,
        encoding='utf-8',
        atTime=None
    )

    console_handler = logging.StreamHandler()

    formatter = logging.Formatter(
        '%(asctime)s - %(threadName)s - %(levelname)s - %(name)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )

    file_handler.setFormatter(formatter)
    console_handler.setFormatter(formatter)

    _app_logger = logging.getLogger(logger_name)

    # Determine log level based on app_config.debug
    # Import here to avoid circular imports
    try:
        from app.config import app_config
        # If app_config.debug is True:
        #   - Level = DEBUG: shows ALL logs (DEBUG, INFO, WARNING, ERROR, CRITICAL) in console and file
        # If app_config.debug is False:
        #   - Level = INFO: shows INFO, WARNING, ERROR, CRITICAL (NOT DEBUG) in console and file
        log_level = logging.DEBUG if app_config.debug else logging.INFO
    except ImportError:
        # Fallback if app_config is not available yet
        log_level = logging.INFO

    _app_logger.setLevel(log_level)

    _app_logger.handlers.clear()

    _app_logger.addHandler(file_handler)
    _app_logger.addHandler(console_handler)

    _app_logger.propagate = False

    return _app_logger


def get_app_logger():
    global _app_logger

    if _app_logger is None:
        _app_logger = setup_app_logger()

    return _app_logger


logger = get_app_logger()
