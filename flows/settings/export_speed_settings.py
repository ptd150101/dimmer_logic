"""
This script is used to export speed settings dot pattern image from raw file
"""
import argparse
import os
import queue
import threading

import cv2
import numpy as np
from metavision_sdk_ui import MTWindow, UIKeyEvent, EventLoop, UIAction

from app.config import IntrinsicSettings, PerspectiveSettings, app_config
from app.core.enums import SensorFilter, Screen, StatusCode
from app.event_processing.dot_detector import DotDetector
from app.hardware.event_sensor.algo import ActivitySTCFilter
from app.hardware.event_sensor.prophesee import Sensor
from app.pipe.pipe_utils import get_pipe_client
from app.utils import common, img_utils


def get_args():
    parser = argparse.ArgumentParser(description="Export speed setting from dot raw file")

    parser.add_argument("--raw_path",
                        default=None,
                        type=str,
                        help="Path to raw file")

    parser.add_argument("--use_sensor",
                        default=None,
                        type=int,
                        help="Use sensor or not")

    parser.add_argument("--bias_path",
                        default=None,
                        help="Path to bias file")

    parser.add_argument("--delta_t",
                        type=int,
                        default=None,
                        help="Delta t")

    parser.add_argument("--intrinsics_path",
                        default=None,
                        type=str,
                        help="Path to intrinsic file")

    parser.add_argument("--perspective_path",
                        default=None,
                        type=str,
                        help="Path to perspective file")

    parser.add_argument('--pattern_cols',
                        default=None,
                        type=int,
                        help='Number of columns in the pattern')

    parser.add_argument('--pattern_rows',
                        default=None,
                        type=int,
                        help='Number of rows in the pattern')

    parser.add_argument("--resize_dot_pattern",
                        default=None,
                        type=int,
                        help="Resize dot pattern")
    parser.add_argument("--dot_score",
                        default=None,
                        type=float,
                        help="Dot score")

    parser.add_argument("--dot_pattern_path",
                        default=None,
                        type=str,
                        help="Path to dot pattern")

    parser.add_argument('--export_dir',
                        default=None,
                        type=str,
                        help='Directory to save the speed settings')



    return parser.parse_args()


def run(client, config):
    if client:
        client.send(
            screen=Screen.SCREEN_A_3,
            status_code="D007"
        )
    sensor = Sensor()
    sensor.load_device(config.raw_path, config.use_sensor)
    if config.dot_pattern_path is None:
        print("Dot pattern image not found")
        return
    if config.bias_path:
        biases = common.load_bias_from_file(config.bias_path)
        print("Setting bias:", biases)
        sensor.set_bias_setting(biases)
    mv_it = sensor.event_iterations(config.delta_t)
    width, height = sensor.camera_size()
    filter_algo = ActivitySTCFilter(width, height, config.delta_t, SensorFilter.NONE)
    event_buffer = ActivitySTCFilter.get_empty_output_buffer()
    intrinsics = IntrinsicSettings.load_config_file(config.intrinsics_path)
    intrinsics.calculate_optimal_camera_matrix((width, height), 1)
    perspective = PerspectiveSettings.load_config_file(config.perspective_path)
    # Dot detector
    dot_detector = DotDetector(
        config.pattern_cols,
        config.pattern_rows,
        config.dot_pattern_path,
        config.resize_dot_pattern,
        dot_score=config.dot_score)
    speed_name = f"speed_{img_utils.get_name_with_time()}"

    recording_flag = True
    use_sensor_flag = config.use_sensor
    if use_sensor_flag:
        recording_flag = False

    stop_image = np.zeros(shape=(height, width, 3), dtype=np.uint8)
    stop_image = img_utils.draw_text_in_image(stop_image, 'Press P to get a DOT', (0, 255, 0))
    black_img = np.zeros(shape=(height, width, 3), dtype=np.uint8)

    event_queue = queue.Queue(maxsize=10)

    def event_thread_func():
        for ev in mv_it:
            try:
                event_queue.put(ev, timeout=0.1)
            except queue.Full:
                pass
        event_queue.put(None)

    event_thread = threading.Thread(target=event_thread_func, daemon=True)
    event_thread.start()

    with MTWindow("Dot Detector", width, height, MTWindow.RenderMode.BGR) as sensor_window:
        def sensor_keyboard_cb(key, scancode, action, mods):
            nonlocal recording_flag
            nonlocal use_sensor_flag
            nonlocal dot_detector

            if action != UIAction.RELEASE:
                return
            if key in [UIKeyEvent.KEY_ESCAPE, UIKeyEvent.KEY_Q]:
                sensor_window.set_close_flag()

            if key == UIKeyEvent.KEY_P:
                if use_sensor_flag:
                    recording_flag = not recording_flag
                    if not recording_flag:
                        print("Stop")
                        dot_detector.clear()
                    else:
                        print("Start")

        sensor_window.set_keyboard_callback(sensor_keyboard_cb)
        while True:
            EventLoop.poll_and_dispatch()
            if sensor_window.should_close():
                break
            try:
                ev = event_queue.get_nowait()
            except queue.Empty:
                ev = []

            if ev is None:
                break
            if recording_flag:
                event_number = len(ev)
                if event_number == 0:
                    sensor_window.show_async(black_img)
                    continue
                filter_algo.process_events(ev, event_buffer)
                event_time = max(ev['t'])
                original_image = img_utils.calculate_event_to_image(event_buffer.numpy(), width, height)
                original_image = original_image.astype(np.uint8)
                calibrated_image = intrinsics.process_calibration_image(original_image)
                perspective_img = perspective.process_perspective(calibrated_image)
                dot_img = cv2.cvtColor(perspective_img, cv2.COLOR_GRAY2BGR)
                dot_detector.detect_dot(perspective_img)
                dot_detector.collect_top_dots(event_time)
                if len(dot_detector.top_points) > 0 and dot_detector.is_full_match_pattern() and dot_detector.identify_rows_columns():
                    dot_detector.show_dot_boxes(dot_img)
                    top_left = dot_detector.top_points[-1]
                    t_x = int(top_left[0])
                    t_y = int(top_left[1])
                    cv2.circle(dot_img, (t_x, t_y), 5, (0, 255, 0), -1)

                    settings = dot_detector.export_speed_setting()
                    if settings:
                        export_path = os.path.join(config.export_dir, f"{speed_name}.json")
                        common.save_json_to_file(settings, export_path)
                        if client:
                            client.send(
                                screen=Screen.SCREEN_A_3,
                                status_code="D008",
                                data=export_path
                            )
                    dot_detector.show_status_export_speed(dot_img, settings)
                dot_detector.clear_dot_boxes()
                sensor_window.show_async(dot_img)
            else:
                sensor_window.show_async(stop_image)

        if client:
            client.send(
                screen=Screen.SCREEN_A_3,
                status_code="D009"
            )
            client.close()


if __name__ == '__main__':
    client = get_pipe_client()
    try:
        args = get_args()
        attributes = ['raw_path',
                      'use_sensor',
                      'bias_path',
                      'delta_t',
                      'intrinsics_path',
                      'perspective_path',
                      'pattern_cols',
                      'pattern_rows',
                      'resize_dot_pattern',
                      'dot_pattern_path',
                      'export_dir',
                      'dot_score']
        common.load_with_env(args, app_config, attributes)
        run(client, args)
    except Exception as e:
        print(e)
        if client:
            client.send(
                screen=Screen.SCREEN_A_3,
                status_code=StatusCode.ERROR_EXCEPTION,
                message=str(e)
            )
    finally:
        print("Done")
        exit(0)
