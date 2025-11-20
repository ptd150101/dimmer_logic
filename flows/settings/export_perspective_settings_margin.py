"""
Export perspective settings with margin
"""
import argparse
import os
import traceback
from typing import List

import cv2

from app.config import app_config
from app.core.enums import Screen, StatusCode
from app.event_processing.dot_detector import DotDetector
from app.pipe.pipe_utils import get_pipe_client
from app.utils import common, img_utils
from app.utils.common import save_json_to_file


def get_args():
    parser = argparse.ArgumentParser(description="Export perspective settings with margin")

    parser.add_argument('--pattern_path',
                        default=None,
                        type=str,
                        help='Path to the pattern image')

    parser.add_argument("--margin",
                        default=None,
                        type=str,
                        help="Margin")

    parser.add_argument("--pattern_cols",
                        default=None,
                        type=int,
                        help="Pattern columns")

    parser.add_argument("--pattern_rows",
                        default=None,
                        type=int,
                        help="Pattern rows")

    parser.add_argument("--resize_dot_pattern",
                        default=None,
                        type=int,
                        help="Resize dot pattern")

    parser.add_argument("--ratio_perspective",
                        default=None,
                        type=float,
                        help="Ratio perspective")

    parser.add_argument("--dot_score",
                        default=None,
                        type=float,
                        help="Dot score")

    parser.add_argument("--dot_pattern_path",
                        default=None,
                        type=str,
                        help="Path to dot pattern")

    parser.add_argument("--export_dir",
                        default=None,
                        type=str,
                        help="Path to export directory")

    return parser.parse_args()

def validate_margin(margin):
    if margin is None:
        return True
    if len(margin) != 4:
        return False
    return True

def auto_margin(points: list):
    value_left = points[0:2]
    value_top = points[1:3]
    value_right = points[2:4]
    value_bottom = [points[0], points[-1]]

    x_top, y_top = zip(*value_top)
    x_bottom, y_bottom = zip(*value_bottom)
    x_left, y_left = zip(*value_left)
    x_right, y_right = zip(*value_right)

    top = min(y_top)
    bottom = 740 - max(y_bottom)
    left = min(x_left)
    right = 1280 - max(x_right)
    return [top, bottom, left, right]


def run(client, config):
    if client:
        client.send(
            screen=Screen.SCREEN_A_2_2,
            status_code="D004"
        )
    if not config.pattern_path or not common.is_file_exists(config.pattern_path):
        print("Pattern image not found")
        return
    if not config.export_dir:
        print("Export directory not found")
        return
    if config.dot_pattern_path is None:
        print("Dot pattern image not found")
        return
    # Load pattern image
    pattern_img = img_utils.read_gray_image(config.pattern_path)
    dot_detector = DotDetector(config.pattern_cols,
                               config.pattern_rows,
                               config.dot_pattern_path,
                               config.resize_dot_pattern,
                               ratio_perspective=config.ratio_perspective,
                               dot_score=config.dot_score)

    dot_detector.detect_dot(pattern_img)
    if validate_margin(config.margin):
        auto_margin_value = config.margin
    else:
        raise ValueError("Margin is not valid.")
    if dot_detector.is_full_match_pattern() and dot_detector.identify_rows_columns():
        pattern_img_color = cv2.cvtColor(pattern_img, cv2.COLOR_GRAY2BGR)
        result_point = dot_detector.show_dot_boxes(pattern_img_color, is_show_perspective=True)
        if auto_margin_value is None:
            result_margin = auto_margin(result_point)
            auto_margin_value = result_margin
        perspective_settings = dot_detector.export_perspective_setting_with_margin(auto_margin_value)

        # Save perspective settings
        pattern_name = f"perspective_{img_utils.get_name_with_time()}"
        export_path = os.path.join(config.export_dir, f"{pattern_name}.json")
        save_json_to_file(perspective_settings, export_path)
        result_data = {
            "export_path": export_path,
            "auto_margin": auto_margin_value
        }

        if client:
            client.send(
                screen=Screen.SCREEN_A_2_2,
                status_code="D005",
                data=result_data
            )
        # Show results
        cv2.imshow("Dot Detector", pattern_img_color)
        while True:
            key = cv2.waitKey(50) & 0xFF
            if key in [27, ord("q")]:
                break
            if cv2.getWindowProperty("Dot Detector", cv2.WND_PROP_VISIBLE) < 1:
                break
        cv2.destroyAllWindows()
    else:
        print("Perspective has not been created yet.")

    if client:
        client.send(
            screen=Screen.SCREEN_A_2_2,
            status_code="D006"
        )
        client.close()


if __name__ == '__main__':
    client = get_pipe_client()
    try:
        args = get_args()
        attributes = [
            'margin',
            'pattern_cols',
            'pattern_rows',
            'resize_dot_pattern',
            'ratio_perspective',
            'dot_pattern_path',
            'export_dir',
            'pattern_path',
            'dot_score'
        ]
        common.load_with_env(args, app_config, attributes)
        run(client, args)
    except Exception as ex:
        print(ex)
        traceback.print_exc()
        if client:
            client.send(
                screen=Screen.SCREEN_A_2_2,
                status_code=StatusCode.ERROR_EXCEPTION,
                message=str(ex)
            )
    finally:
        print("Done")
