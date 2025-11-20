import configparser
import json
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, List, Optional, Union

from app.core import INI_FILE_PATH
from app.core.datatypes import INISection
from app.core.loggers import get_app_logger
from app.utils import common

logger = get_app_logger()


class INIReader:

    def __init__(self, encoding: str = 'utf-8', allow_no_value: bool = True):

        self.encoding = encoding
        self.config = configparser.ConfigParser(
            allow_no_value=allow_no_value,
            interpolation=configparser.ExtendedInterpolation()
        )
        self.file_path = None
        self.sections_data = {}

    def read_file(self, file_path: Union[str, Path]) -> bool:

        self.file_path = Path(file_path)

        if not self.file_path.exists():
            logger.error(f"File không tồn tại: {file_path}")
            return False

        try:
            # Đọc với encoding được chỉ định
            with open(self.file_path, 'r', encoding=self.encoding) as f:
                self.config.read_file(f)

            logger.info(f"Đã đọc file INI: {file_path}")
            self._parse_sections()
            return True

        except UnicodeDecodeError as e:
            logger.error(f"Lỗi encoding: {e}")
            return False
        except configparser.Error as e:
            logger.error(f"Lỗi format INI: {e}")
            return False
        except Exception as e:
            logger.error(f"Lỗi không xác định: {e}")
            return False

    def _parse_sections(self):
        self.sections_data = {}

        for section_name in self.config.sections():
            section_dict = {}

            for key, value in self.config[section_name].items():
                # Auto-convert types
                section_dict[key] = self._auto_convert_type(value)

            self.sections_data[section_name] = INISection(
                name=section_name,
                data=section_dict
            )

    def _auto_convert_type(self, value: str) -> Any:

        if value is None:
            return None

        if value.lower() in ('true', 'yes', '1', 'on'):
            return True
        elif value.lower() in ('false', 'no', '0', 'off'):
            return False

        try:
            return int(value)
        except ValueError:
            pass

        try:
            return float(value)
        except ValueError:
            pass

        if ',' in value:
            items = [item.strip() for item in value.split(',')]
            # Try to convert list items
            converted_items = []
            for item in items:
                converted_items.append(self._auto_convert_type(item))
            return converted_items

        if value.startswith(('{', '[')) and value.endswith(('}', ']')):
            try:
                return json.loads(value)
            except json.JSONDecodeError:
                pass

        return value.strip('"\'')  # Remove quotes

    def get_section(self, section_name: str) -> Optional[Dict[str, Any]]:

        if section_name in self.sections_data:
            return self.sections_data[section_name].data
        return None

    def get_value(self, section: str, key: str, default: Any = None) -> Any:

        section_data = self.get_section(section)
        if section_data:
            return section_data.get(key, default)
        return default

    def get_all_sections(self) -> Dict[str, Dict[str, Any]]:

        return {name: section.data for name, section in self.sections_data.items()}

    def search_key(self, key: str) -> Dict[str, Any]:

        results = {}
        for section_name, section in self.sections_data.items():
            if key in section.data:
                results[section_name] = section.data[key]
        return results

    def validate_required_keys(self, required_config: Dict[str, List[str]]) -> bool:

        missing = []

        for section_name, required_keys in required_config.items():
            if section_name not in self.sections_data:
                missing.append(f"Section '{section_name}' bị thiếu")
                continue

            section_data = self.sections_data[section_name].data
            for key in required_keys:
                if key not in section_data:
                    missing.append(f"Key '{key}' trong section '{section_name}' bị thiếu")

        if missing:
            logger.error("Thiếu cấu hình bắt buộc:")
            for item in missing:
                logger.error(f"  - {item}")
            return False

        return True

    def export_to_json(self, output_path: str = None) -> str:
        data = self.get_all_sections()
        json_str = json.dumps(data, indent=2, ensure_ascii=False)

        if output_path:
            with open(output_path, 'w', encoding='utf-8') as f:
                f.write(json_str)
            logger.info(f"Đã export sang JSON: {output_path}")

        return json_str

    def get_statistics(self) -> Dict[str, Any]:
        total_sections = len(self.sections_data)
        total_keys = sum(len(section.data) for section in self.sections_data.values())

        section_stats = {}
        for name, section in self.sections_data.items():
            section_stats[name] = {
                'keys_count': len(section.data),
                'types': {}
            }

            # Count types
            for value in section.data.values():
                type_name = type(value).__name__
                section_stats[name]['types'][type_name] = \
                    section_stats[name]['types'].get(type_name, 0) + 1

        return {
            'file_path': str(self.file_path),
            'total_sections': total_sections,
            'total_keys': total_keys,
            'sections': section_stats,
            'parsed_at': datetime.now().isoformat()
        }


class IRPortConfig:

    def __init__(self, ini_file: str = INI_FILE_PATH):
        self._load_ini_data(ini_file)

    def _load_ini_data(self, ini_file):
        if common.is_file_exists(ini_file):
            reader = INIReader(encoding='utf-8')
            reader.read_file(ini_file)
            self.obj_ir_port = reader.get_value('obj_ir', 'port', None)
            self.obj_ir_baud_rate = reader.get_value('obj_ir', 'baudrate', None)

            self.ai_ir_port = reader.get_value('ai_ir', 'port', None)
            self.ai_ir_baud_rate = reader.get_value('ai_ir', 'baudrate', None)

            self.lamp_ir_port = reader.get_value('lamp_ir', 'port', None)
            self.lamp_ir_baud_rate = reader.get_value('lamp_ir', 'baudrate', None)

            self.lamp_port = reader.get_value('lamp', 'port', None)
        else:
            self.obj_ir_port = None
            self.obj_ir_baud_rate = None

            self.ai_ir_port = None
            self.ai_ir_baud_rate = None

            self.lamp_ir_port = None
            self.lamp_ir_baud_rate = None

            self.lamp_port = None
