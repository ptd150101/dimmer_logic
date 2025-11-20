import os.path
from pathlib import Path

from dotenv import load_dotenv

ROOT_DIR = Path(__file__).parent.parent.parent.absolute()
DATA_DIR = os.path.join(ROOT_DIR, 'data')
DOT_PATTERN_TEMPLATE_DIR = os.path.join(DATA_DIR, 'dot_template')
ENV_FILE_PATH = os.path.join(ROOT_DIR, '.env')
INI_FILE_PATH = os.path.join(ROOT_DIR, 'config.ini')
APP_LOGS_DEFAULT = os.path.join(ROOT_DIR, 'logs')
# Load from env file
if os.path.exists(ENV_FILE_PATH):
    load_dotenv(dotenv_path=ENV_FILE_PATH)
