"""
Common function for system utilities.
"""
import json
import os.path
import shutil
from pathlib import Path
from typing import Optional, Dict, Any, List, Union, Tuple

import yaml

from app.core.enums import Delimiter
import pygetwindow as gw
import tkinter as tk


def is_file_exists(file_path: str) -> bool:
    return os.path.exists(file_path)


def load_json_file(file_path: str) -> Optional[Dict[str, Any]]:
    if is_file_exists(file_path):
        with open(file_path, 'r', encoding='utf-8') as file:
            try:
                result = json.load(file)
                return result
            except json.JSONDecoder as exc:
                print(exc)
                return result
    else:
        raise FileNotFoundError(f"File not found: {file_path}")


def load_yaml_file(file_path: str) -> Dict[str, Any]:
    if is_file_exists(file_path):
        with open(file_path, 'r', encoding='utf-8') as stream:
            try:
                result = yaml.load(stream, Loader=yaml.FullLoader)
                return result
            except yaml.YAMLError as exc:
                print(exc)
                return result
    else:
        raise FileNotFoundError(f"File not found: {file_path}")


def save_to_yaml(data: Dict[str, Any], yaml_file_path: str) -> bool:
    parent_dir = Path(yaml_file_path).parent.absolute()
    os.makedirs(parent_dir, exist_ok=True)
    try:
        with open(yaml_file_path, 'w', encoding='utf-8') as outfile:
            yaml.dump(data, outfile, default_flow_style=False, allow_unicode=True)
        print("Saved: ", yaml_file_path)
        return True
    except Exception as exc:
        print(f"Error saving YAML file: {exc}")
        return False


def save_json_to_file(data: Dict[str, Any], file_path: str) -> bool:
    parent_dir = Path(file_path).parent.absolute()
    os.makedirs(parent_dir, exist_ok=True)
    try:
        with open(file_path, 'w', encoding='utf-8') as file:
            json.dump(data, file, indent=4)
        print("Saved: ", file_path)
        return True
    except Exception as ex:
        print(f"Error saving JSON file: {ex}")
        return False


def files_from_directory(results: List[str], root_dir: str, file_suffix: str) -> None:
    if os.path.isdir(root_dir):
        for sub_dir in os.listdir(root_dir):
            sub_dir_path = os.path.join(root_dir, sub_dir)
            files_from_directory(results, sub_dir_path, file_suffix)
    elif root_dir.endswith(file_suffix):
        results.append(root_dir)


def clear_folder(folder_dir: str) -> None:
    if os.path.exists(folder_dir):
        shutil.rmtree(folder_dir)
        os.makedirs(folder_dir, exist_ok=True)
    else:
        os.makedirs(folder_dir, exist_ok=True)
    print(f"Cleared folder: {folder_dir}")


def load_bias_from_file(bias_file: str) -> Dict[str, Any]:
    biases = {}
    if is_file_exists(bias_file):
        try:
            with open(bias_file, 'r', encoding='utf-8') as file:
                for line in file:
                    if line.startswith('%'):
                        continue
                    splits = line.split("%")
                    key = splits[1].strip()
                    value = int(splits[0].strip())
                    biases[key] = value
        except Exception as ex:
            print(ex)
            return biases
    return biases


def load_with_env(config, app_config, attributes):
    for attr in attributes:
        if getattr(config, attr) is None:
            setattr(config, attr, getattr(app_config, attr))
    print(config)


def convert_to_device_roi(roi_text: str):
    try:
        points = roi_text.split(Delimiter.LINE)
        if len(points) != 2:
            return None
        data = []
        for point in points:
            values = point.split(Delimiter.X)
            x1, x2 = int(values[0]), int(values[1])
            data.append(x1)
            data.append(x2)
        return data
    except Exception as ex:
        print(ex)
        return None


def load_window_size(window_text: Optional[str]) -> Union[Tuple[int, int], None]:
    """
    Load window size from text
    :param window_text: data from env file
    :return: window size
    """
    if isinstance(window_text, tuple):
        return window_text
    if window_text:
        data = window_text.split(Delimiter.X)
        assert len(data) == 2
        return int(data[0]), int(data[1])
    return None


def safe_get_window(title):
    try:
        windows = gw.getWindowsWithTitle(title)
        return windows[0] if windows else None
    except gw.PyGetWindowException as e:
        print(f"[WARNING] Could not access window '{title}': {e}")
        return None


def get_screen_size():
    root = tk.Tk()
    root.withdraw()
    return root.winfo_screenwidth(), root.winfo_screenheight()


def move_window(title, x, y):
    wins = gw.getWindowsWithTitle(title)
    if wins:
        wins[0].moveTo(x, y)


def safe_move_window(title, x, y):
    try:
        move_window(title, x, y)
    except gw.PyGetWindowException as e:
        print(f"[WARNING] Could not move window '{title}': {e}")
