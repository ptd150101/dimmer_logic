from typing import Dict, Any

from app.utils import common


class BaseSettings:

    def __init__(self, settings: Dict[str, Any]):
        self.settings = settings

    @classmethod
    def load_config_file(cls, file_path: str):
        config = common.load_json_file(file_path)
        return cls(config)

    @classmethod
    def load_yaml_config(cls, yaml_file: str):
        config = common.load_yaml_file(yaml_file)
        return cls(config)
