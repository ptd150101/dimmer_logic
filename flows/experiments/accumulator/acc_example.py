import argparse
import traceback

import cv2
import numpy as np
from metavision_sdk_ui import MTWindow, UIKeyEvent, EventLoop, UIAction

from app.config import app_config, IntrinsicSettings, PerspectiveSettings, SpeedSettings
from app.core.constants import DEFAULT_HISTOGRAM_ZERO, INT16_MAX_VALUE
from app.core.datatypes import HistogramAccumulatorConfig
from app.core.loggers import get_app_logger
from app.event_processing.base.accumulator import HistogramAccumulator
from app.hardware.event_sensor.algo import ROIFilterAlgo, ActivitySTCFilter
from app.hardware.event_sensor.prophesee import Sensor
from app.utils import common, img_utils
import cupy as cp

logger = get_app_logger()


def get_args():
    parser = argparse.ArgumentParser(description="Process event-based sensor data.")
    parser.add_argument("--raw_path", type=str, help="Path to raw file")
    parser.add_argument("--use_sensor", type=int, help="Use sensor or not")
    parser.add_argument("--bias_path", help="Path to bias file")
    parser.add_argument("--delta_t", type=int, help="Delta t")
    parser.add_argument("--intrinsics_path", type=str, help="Path to intrinsic file")
    parser.add_argument("--perspective_path", type=str, help="Path to perspective file")
    parser.add_argument("--speed_path", type=str, help="Path to speed file")
    parser.add_argument("--histogram_add_pixel_params", type=float, help="Histogram add pixel params")
    parser.add_argument("--export_dir", type=str, help="Path to export histogram directory")
    parser.add_argument("--use_stc", type=int, help="Use STC Yes=1/No=0")
    parser.add_argument("--sensor_filter", type=int, help="0: None, 1:STC, 2:Trail")
    parser.add_argument("--sensor_filter_threshold", type=int, help="Sensor filter threshold")
    parser.add_argument("--skip_frame", type=int, help="Skip frame")
    parser.add_argument("--add_queue_flag", type=int, help="Add queue flag")
    parser.add_argument("--on_event_his_value", type=int, help="On event histogram value")
    parser.add_argument("--off_event_his_value", type=int, help="Off event histogram value")
    parser.add_argument("--roi_setting", type=str, help="Roi Setting")
    parser.add_argument("--mask_img_thresh_1", type=int, help="Mask image thresh 1")
    parser.add_argument("--mask_img_thresh_2", type=int, help="Mask image thresh 2")
    parser.add_argument("--mask_minimal_area", type=int, help="Mask minimal area")
    parser.add_argument("--show_his_image_window", type=str, help="Show histogram image window")
    parser.add_argument("--show_image_window", type=str, help="Show window of prophesee")
    return parser.parse_args()


def cleanup_gpu_resources():
    """
    Clean up GPU resources before queue cleanup to prevent deadlocks
    """
    try:
        logger.info("Cleaning up GPU resources...")

        # Import here to avoid issues if CUDA is not available
        try:
            import cupy as cp
            from numba import cuda

            if cuda.is_available():
                # Synchronize all CUDA operations
                cuda.synchronize()
                logger.info("CUDA synchronized")

                # Free all memory pools
                cp.get_default_memory_pool().free_all_blocks()
                logger.info("GPU memory pools freed")

                # Free pinned memory if available
                if hasattr(cp, 'get_default_pinned_memory_pool'):
                    try:
                        cp.get_default_pinned_memory_pool().free_all_blocks()
                        logger.info("Pinned memory pools freed")
                    except Exception as e:
                        logger.warning(f"Could not free pinned memory: {e}")

        except ImportError:
            logger.info("CUDA not available, skipping GPU cleanup")

    except Exception as e:
        logger.error(f"Error during GPU cleanup: {e}")


def export_histogram(histogram_image, current_time_us, last_us):
    histogram_normalize = img_utils.filter_his_zero_value(
        cp,
        histogram_image,
        his_zero=DEFAULT_HISTOGRAM_ZERO
    )
    his_equalize_img = img_utils.histogram_equalization_image_gpu(histogram_normalize, return_cpu=False)

    histogram_16bit_img = img_utils.normalize_image_by_cp_and_np(
        cp,
        his_equalize_img,
        bits=INT16_MAX_VALUE
    )
    histogram_numpy = cp.asnumpy(histogram_16bit_img)
    his_8bit_img = (histogram_numpy / 256).astype(np.uint8)
    cv2.imwrite(f"his_{current_time_us}-{last_us}-{abs(current_time_us-last_us)}.png", his_8bit_img)


def run(config):
    sensor = Sensor()
    sensor.load_device(config.raw_path, config.use_sensor)
    if config.bias_path:
        biases = common.load_bias_from_file(config.bias_path)
        logger.info(f"Setting bias:{biases}")
        sensor.set_bias_setting(biases)

    sensor_width, sensor_height = sensor.camera_size()

    roi_filter_algo = None
    if config.roi_setting:
        roi_data = common.convert_to_device_roi(config.roi_setting)
        if roi_data:
            roi_window = Sensor.convert_to_window(roi_data)
            sensor.set_window(roi_window, True)
            if not config.use_sensor:
                roi_filter_algo = ROIFilterAlgo(roi_data)

    filter_algo = ActivitySTCFilter.init_filter_algo(
        sensor_width,
        sensor_height,
        config.delta_t,
        config.sensor_filter_threshold,
        config.sensor_filter)

    mv_it = sensor.event_iterations(config.delta_t)

    # Event buffer
    event_buffer = ActivitySTCFilter.get_empty_output_buffer()
    roi_event_buffer = ROIFilterAlgo.get_empty_output_buffer()

    #### Setting

    intrinsic_setting = IntrinsicSettings.load_config_file(config.intrinsics_path)
    intrinsic_setting.calculate_optimal_camera_matrix((sensor_width, sensor_height), 1)
    perspective_setting = PerspectiveSettings.load_config_file(config.perspective_path)
    speed_setting = SpeedSettings.load_config_file(config.speed_path)

    #### UI
    show_histogram_window = common.load_window_size(config.show_his_image_window)
    show_image_window = common.load_window_size(config.show_image_window)
    s_window_height = h_window_height = sensor_height
    s_window_width = h_window_width = sensor_width
    if show_image_window:
        s_window_width, s_window_height = show_image_window
    if show_histogram_window:
        h_window_width, h_window_height = show_histogram_window

    ori_width, ori_height = perspective_setting.wrap_size
    pov_duration_us = perspective_setting.calculate_pov_duration_us(speed_setting.pixel_y)

    his_config = HistogramAccumulatorConfig(
        width=ori_width,
        height=ori_height,
        max_height=app_config.max_height,
        on_value=config.on_event_his_value,
        off_value=config.off_event_his_value,
        intrinsic_setting=intrinsic_setting,
        perspective_setting=perspective_setting,
        speed_setting=speed_setting,
        correction_speed_params=config.histogram_add_pixel_params,
        roi_setting=config.roi_setting,
        calibration_obj_count=app_config.calibration_obj_count,
        calibration_activity_threshold=app_config.calibration_activity_threshold,
        calibration_trigger_zone_height_px=app_config.calibration_trigger_zone_height_px,
        stop_delay_ms=app_config.stop_delay_ms,
        ir_pov_diff_ms=app_config.ir_pov_diff_ms,
        pov_duration_us=pov_duration_us,
        obj_margin_pixel=app_config.obj_margin_pixel,
        skip_calibration=app_config.skip_calibration,
    )
    accumulator = HistogramAccumulator(
        config=his_config
    )

    screen_w, screen_h = common.get_screen_size()
    try:
        with MTWindow("Sensor", s_window_width, s_window_height, MTWindow.RenderMode.GRAY) as sensor_window:
            his_window = MTWindow("Histogram", h_window_width, h_window_height, MTWindow.RenderMode.BGR)
            try:
                his_window.__enter__()
                win_sensor = common.safe_get_window("Sensor")
                win_hist = common.safe_get_window("Histogram")
                if win_hist:
                    positions = {
                        "Sensor": (0, 0),
                        "Histogram": (screen_w - win_hist.width, 0),
                    }
                    for title, (x, y) in positions.items():
                        common.safe_move_window(title, x, y)

                def sensor_keyboard_cb(key, scancode, action, mods):

                    if action != UIAction.RELEASE:
                        return
                    if key in [UIKeyEvent.KEY_ESCAPE, UIKeyEvent.KEY_Q]:
                        logger.info("Quit")
                        sensor_window.set_close_flag()
                        his_window.set_close_flag()

                # handle keyboard
                sensor_window.set_keyboard_callback(sensor_keyboard_cb)
                his_window.set_keyboard_callback(sensor_keyboard_cb)

                # Start thread
                frame_count = 0
                for events in mv_it:
                    EventLoop.poll_and_dispatch()

                    if sensor_window.should_close() or his_window.should_close():
                        break

                    current_event_us = mv_it.get_current_time()

                    if len(events) > 0:
                        filter_algo.process_events(events, event_buffer)
                        if roi_filter_algo is not None:
                            roi_filter_algo.process_event(event_buffer, roi_event_buffer)
                            event_numpy = roi_event_buffer.numpy()
                        else:
                            event_numpy = event_buffer.numpy()
                    else:
                        event_numpy = events
                    if len(event_numpy) == 0:
                        continue
                    if len(event_numpy) > 0:
                        current_event_us = event_numpy['t'][0]

                    accumulator.process_events(event_numpy, current_event_us)
                    original_image = img_utils.calculate_event_to_image(event_numpy, sensor_width,
                                                                        sensor_height)

                    original_image = original_image.astype(np.uint8)
                    sensor_window.show_async(original_image)

                    frame_count += 1
                    if frame_count % 1 == 0:
                        histogram_img = accumulator.histogram_buffer.copy()
                        last_us = accumulator.last_timestamp_us
                        export_histogram(histogram_img, current_event_us, last_us)

                histogram_img = accumulator.histogram_buffer.copy()
                export_histogram(histogram_img, current_event_us)

            finally:
                try:
                    his_window.__exit__(None, None, None)
                except Exception as ex:
                    print(f"[WARNING] Error while exiting Histogram window: {ex}")
                his_window = None


    except Exception as ex:
        logger.error(f"Exception: {ex}")
        logger.error(ex, exc_info=True)

    finally:
        logger.info("Close threading...!!!")
        cleanup_gpu_resources()

        logger.info("Enhanced shutdown sequence completed!")
        logger.info("Close threading finished!!!")


if __name__ == '__main__':

    try:
        args = get_args()
        attributes = [
            'raw_path',
            'use_sensor',
            'bias_path',
            'delta_t',
            'roi_setting',
            'sensor_filter',
            'sensor_filter_threshold',
            'intrinsics_path',
            'perspective_path',
            'speed_path',

            'histogram_add_pixel_params',
            'on_event_his_value',
            'off_event_his_value',
            'add_queue_flag',
            'skip_frame',

            'mask_img_thresh_1',
            'mask_img_thresh_2',
            'mask_minimal_area',

            'export_dir',

            'show_image_window',
            'show_his_image_window'
        ]
        common.load_with_env(args, app_config, attributes)
        run(args)
    except Exception as ex:
        logger.error(f"Error: {ex}")
        traceback.print_exc()
    finally:
        logger.info("Done")
