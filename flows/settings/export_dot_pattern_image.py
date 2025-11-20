import argparse
import os
import queue
import threading
import traceback

import cv2
import numpy as np
from metavision_sdk_ui import MTWindow, UIKeyEvent, EventLoop, UIAction

from app.config import app_config, IntrinsicSettings
from app.core.enums import Screen, StatusCode, SensorFilter
from app.event_processing.dot_detector import DotDetector
from app.hardware.event_sensor.algo import ActivitySTCFilter
from app.hardware.event_sensor.prophesee import Sensor
from app.pipe.pipe_utils import get_pipe_client
from app.utils import common, img_utils


def get_args():
    parser = argparse.ArgumentParser(description="Export dot pattern image from raw file")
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

    parser.add_argument("--pattern_cols",
                        default=None,
                        type=int,
                        help="Pattern columns")

    parser.add_argument("--pattern_rows",
                        default=None,
                        type=int,
                        help="Pattern rows")

    parser.add_argument("--resize_dot_pattern",
                        type=int,
                        help="Resize dot pattern")

    parser.add_argument("--dot_score",
                        type=float,
                        help="Dot score")

    parser.add_argument("--dot_pattern_path",
                        type=str,
                        help="Path to dot pattern")

    parser.add_argument("--dot_box_dir",
                        type=str,
                        help="Path to dot box dir")

    parser.add_argument("--export_dir",
                        type=str,
                        help="Path to export directory")

    return parser.parse_args()


def run(client, config):
    if client:
        client.send(
            screen=Screen.SCREEN_A_2_1,
            status_code="D001"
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
    dot_detector = DotDetector(config.pattern_cols,
                               config.pattern_rows,
                               config.dot_pattern_path,
                               config.resize_dot_pattern,
                               save_dot_box_dir=config.dot_box_dir,
                               dot_score=config.dot_score,
                               client=client)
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
        pattern_count = 0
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
                original_image = img_utils.calculate_event_to_image(event_buffer.numpy(), width, height)
                original_image = original_image.astype(np.uint8)
                calibrated_image = intrinsics.process_calibration_image(original_image)
                dot_img = cv2.cvtColor(calibrated_image, cv2.COLOR_GRAY2BGR)
                dot_detector.detect_dot(calibrated_image)
                dot_img = dot_img.astype(np.uint8)

                if dot_detector.is_full_match_pattern() and dot_detector.identify_rows_columns() and config.export_dir is not None:
                    dot_detector.show_dot_boxes(dot_img)
                    save_path = os.path.join(config.export_dir, f"pattern_{pattern_count}.png")
                    img_utils.save_image(calibrated_image, save_path)
                    pattern_count += 1
                    if client:
                        client.send(
                            screen=Screen.SCREEN_A_2_1,
                            data=save_path,
                            status_code="D002"
                        )
                sensor_window.show_async(dot_img)
                dot_detector.clear_dot_boxes()
            else:
                sensor_window.show_async(stop_image)
    if client:
        client.send(
            screen=Screen.SCREEN_A_2_1,
            status_code="D003"
        )
        client.close()


if __name__ == '__main__':
    client = get_pipe_client()
    try:
        args = get_args()
        attributes = [
            'raw_path',
            'use_sensor',
            'delta_t',
            'bias_path',
            'intrinsics_path',
            'pattern_cols',
            'pattern_rows',
            'dot_score',
            'resize_dot_pattern',
            'dot_pattern_path',
            'dot_box_dir',
            'export_dir',
        ]
        common.load_with_env(args, app_config, attributes)
        run(client, args)
    except Exception as e:
        traceback.print_exc()
        print(e)
        if client:
            client.send(
                screen=Screen.SCREEN_A_2_1,
                status_code=StatusCode.ERROR_EXCEPTION,
                message=str(e)
            )
    finally:
        print("Done")
        exit(0)
