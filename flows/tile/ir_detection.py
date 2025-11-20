import argparse
import queue
import sys
import time
import traceback

from metavision_sdk_ui import MTWindow, UIKeyEvent, EventLoop, UIAction

from app.ai.pipelines.cut_processor import OptimizerSegmentHistogramGPU
from app.ai.pipelines.fastflow_infers import AIThread
from app.ai.pipelines.io_processor import AsyncIOHandler
from app.ai.pipelines.visualize_processor import VisualizeThread
from app.config import app_config, IntrinsicSettings, PerspectiveSettings, SpeedSettings
from app.config.ir_port_config import IRPortConfig
from app.core import INI_FILE_PATH
from app.core.constants import DEFAULT_HISTOGRAM_ZERO
from app.core.datatypes import SensorReaderConfig, SensorDisplayParams, NormalHisConfig, \
    InferSetting, HeatMapConfig, OptimizedHisConfig, VisualConfig, OptiGpuSegmentConfig
from app.core.enums import LearnMethod, Screen, StatusCode, IRCommand
from app.core.loggers import get_app_logger
from app.event_processing.histogram_processor import HistogramAccThread
from app.event_processing.normal_histogram_processor import NormalHistogramThread
from app.event_processing.sensor_display import SensorDisplayThread
from app.event_processing.sensor_reader import SensorReader
from app.pipe.pipe_utils import get_pipe_client
from app.utils import common

logger = get_app_logger()


def get_args():
    parser = argparse.ArgumentParser(description="Process event-based sensor data.")
    parser.add_argument("--raw_path", type=str, help="Path to raw file")
    parser.add_argument("--use_sensor", type=int, help="Use sensor or not")
    parser.add_argument("--bias_path", help="Path to bias file")
    parser.add_argument("--delta_t", type=int, help="Delta t")
    parser.add_argument("--sensor_filter", type=int, help="0: None, 1:STC, 2:Trail")
    parser.add_argument("--sensor_filter_threshold", type=int, help="Sensor filter threshold")
    parser.add_argument("--roi_setting", type=str, help="Roi Setting")

    parser.add_argument("--intrinsics_path", type=str, help="Path to intrinsic file")
    parser.add_argument("--perspective_path", type=str, help="Path to perspective file")
    parser.add_argument("--speed_path", type=str, help="Path to speed file")

    parser.add_argument("--histogram_add_pixel_params", type=float, help="Histogram add pixel params")
    parser.add_argument("--on_event_his_value", type=int, help="On event histogram value")
    parser.add_argument("--off_event_his_value", type=int, help="Off event histogram value")
    parser.add_argument("--add_queue_flag", type=int, help="Add queue flag")

    parser.add_argument('--learn_method', type=int, choices=[LearnMethod.PATCH, LearnMethod.PARALLEL],
                        help="Mode to run: '0: patch' for a single model, '1:parallel' for two models.")
    parser.add_argument('--overlap', type=float, help="Overlap ratio between patches.")

    # Arguments for model 1 (required for both modes)
    parser.add_argument('--m1_patch_size', type=int, help="Patch size for model 1.")
    parser.add_argument('--m1_input_size', type=int, help="Input size for model 1.")
    parser.add_argument('--backbone', type=str, help="Backbone name for model.")
    parser.add_argument('--m1_weight_path', type=str,
                        help="Path to the weight file for model 1.")

    # Arguments for model 2 (only for 'parallel' mode)
    parser.add_argument('--m2_patch_size', type=int, help="Patch size for model 2 (for 'parallel' mode).")
    parser.add_argument('--m2_input_size', type=int, help="Input size for model 2.")
    parser.add_argument('--m2_weight_path', type=str,
                        help="Path to the weight file for model 2 (for 'parallel' mode).")
    parser.add_argument('--combine_method', type=str, choices=['sum', 'mean', 'max', 'min'],
                        help="Method for combining anomaly maps (in 'parallel' mode).")
    # arguments heat
    parser.add_argument('--heat_kernel_size',
                        type=int,
                        default=0,
                        help="Blur kernel size for processing heatmap")
    parser.add_argument('--heat_min_area',
                        type=int,
                        default=0,
                        help="Heat min area for processing heatmap")
    parser.add_argument('--heat_threshold',
                        type=int,
                        default=0,
                        help="Heat threshold for processing heatmap")
    parser.add_argument('--heat_min_intensity',
                        type=int,
                        default=0,
                        help="Heat min intensity for processing heatmap")

    parser.add_argument("--export_dir",
                        default=None,
                        type=str, help="Path to export data directory")

    parser.add_argument("--show_his_image_window", type=str, help="Show histogram image window")
    parser.add_argument("--show_image_window", type=str, help="Show window of prophesee")
    parser.add_argument("--image_master_path", type=str, help="Path to master image file")
    parser.add_argument("--ratio_grid", type=str, help="Ratio grid")
    parser.add_argument("--roi_master", type=str, help="ROI master")
    parser.add_argument("--seg_threshold", type=int, help="Threshold of segmentation")
    parser.add_argument("--seg_padding", type=int, help="Padding of segmentation")
    parser.add_argument("--seg_kernel_size", type=int, help="Kernel size of segmentation")
    parser.add_argument("--mask_his_cut_flag", type=int, help="Mask histogram cut flag")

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


def run(client, config):
    if client:
        client.send(
            screen=Screen.SCREEN_D_1,
            status_code="D019"
        )

    ### Queue
    command_queue = queue.Queue()
    control_queue = queue.Queue()
    ai_control_queue = queue.Queue()
    event_queue = queue.Queue(maxsize=1000)
    display_queue = queue.Queue(maxsize=5)
    display_img_queue = queue.Queue(maxsize=3)
    display_his_queue = queue.Queue()
    display_heat_queue = queue.Queue()
    normal_queue = queue.Queue()
    ai_queue = queue.Queue()
    visual_queue = queue.Queue()

    io_handler = AsyncIOHandler(max_workers=4)
    speed_setting = SpeedSettings.load_config_file(config.speed_path)
    ## Sensor reader
    reader_config = SensorReaderConfig(
        raw_path=config.raw_path,
        use_sensor=config.use_sensor,
        bias_path=config.bias_path,
        delta_t=config.delta_t,
        roi_setting=config.roi_setting,
        sensor_filter=config.sensor_filter,
        sensor_filter_threshold=config.sensor_filter_threshold,
        sensor_reader_no_signal_timeout=app_config.sensor_reader_no_signal_timeout,
        time_us_per_pixel=speed_setting.pixel_y
    )
    sensor_reader = SensorReader(
        reader_config,
        control_queue,
        event_queue,
        display_queue,
        command_queue
    )
    #### Setting
    sensor_width, sensor_height = sensor_reader.camera_size
    intrinsic_setting = IntrinsicSettings.load_config_file(config.intrinsics_path)
    intrinsic_setting.calculate_optimal_camera_matrix((sensor_width, sensor_height), 1)
    perspective_setting = PerspectiveSettings.load_config_file(config.perspective_path)
    #### UI
    show_histogram_window = common.load_window_size(config.show_his_image_window)
    show_image_window = common.load_window_size(config.show_image_window)
    s_window_height = h_window_height = sensor_height
    s_window_width = h_window_width = sensor_width
    if show_image_window:
        s_window_width, s_window_height = show_image_window
    if show_histogram_window:
        h_window_width, h_window_height = show_histogram_window

    event_process_config = SensorDisplayParams(
        sensor_width=sensor_width,
        sensor_height=sensor_height,
        on_value=config.on_event_his_value,
        off_value=config.off_event_his_value,
        center_value=app_config.center_value,
        show_window_height=s_window_height,
        show_window_width=s_window_width,
    )

    event_to_frame = SensorDisplayThread(
        event_process_config,
        display_queue,
        display_img_queue,
        command_queue
    )

    ori_width, ori_height = perspective_setting.wrap_size
    his_config = OptimizedHisConfig(
        width=ori_width,
        height=ori_height,
        max_height=app_config.max_height,
        on_value=config.on_event_his_value,
        off_value=config.off_event_his_value,
        intrinsic_setting=intrinsic_setting,
        perspective_setting=perspective_setting,
        speed_setting=speed_setting,
        correction_speed_params=config.histogram_add_pixel_params,
    )

    normal_thread_config = NormalHisConfig(
        his_zero_value=DEFAULT_HISTOGRAM_ZERO,
        show_width=h_window_width,
        show_height=h_window_height,
        export_dir=config.export_dir,
        mask_his_cut_flag=config.mask_his_cut_flag,
    )
    ## TODO add arg for closing_kernel_size
    op_seg_config = OptiGpuSegmentConfig(
        threshold_value=config.seg_threshold,
        padding=config.seg_padding,
        kernel_size=config.seg_kernel_size
    )
    op_his_seg_process = OptimizerSegmentHistogramGPU(
        op_seg_config
    )

    his_thread = HistogramAccThread(
        his_config,
        event_queue,
        normal_queue
    )

    normal_thread = NormalHistogramThread(
        normal_thread_config,
        normal_queue,
        display_his_queue,
        ai_queue,
        op_his_seg_process,
        client,
        send_to_ai_flag=True,
        io_handler=io_handler
    )

    infer_setting = InferSetting(
        learn_method=config.learn_method,
        combine_method=config.combine_method,
        overlap=config.overlap,
        m1_input_size=config.m1_input_size,
        m1_patch_size=config.m1_patch_size,
        m1_weight_path=config.m1_weight_path,

        backbone=config.backbone,
        m2_input_size=config.m2_input_size,
        m2_patch_size=config.m2_patch_size,
        m2_weight_path=config.m2_weight_path,
    )

    heatmap_config = HeatMapConfig(
        kernel_size=config.heat_kernel_size,
        mask_threshold=config.heat_threshold,
        min_area=config.heat_min_area,
        min_intensity=config.heat_min_intensity,
    )

    ai_thread = AIThread(
        infer_setting,
        ai_queue,
        visual_queue,
        heatmap_config=heatmap_config,
    )

    # Visual
    visual_config = VisualConfig(
        master_img_path=config.image_master_path,
        maser_roi=config.roi_master,
        ratio_grid=config.ratio_grid,
        show_his_width=h_window_width,
        show_his_height=h_window_height
    )
    visual_thread = VisualizeThread(
        visual_config,
        visual_queue,
        display_heat_queue,
        display_his_queue,
        export_dir=config.export_dir,
        client=client,
        io_handler=io_handler
    )

    current_obj_id = 0
    ai_current_obj_id = 0
    recording = False
    screen_w, screen_h = common.get_screen_size()

    try:
        with MTWindow("Detect", h_window_width, h_window_height, MTWindow.RenderMode.BGR) as detect_window:
            sensor_window = MTWindow("Sensor", s_window_width, s_window_height, MTWindow.RenderMode.BGR)
            his_window = MTWindow("Histogram", h_window_width, h_window_height, MTWindow.RenderMode.BGR)
            try:
                sensor_window.__enter__()
                his_window.__enter__()
                win_sensor = common.safe_get_window("Sensor")
                win_hist = common.safe_get_window("Histogram")
                win_detect = common.safe_get_window("Detect")
                positions = {}
                if win_sensor:
                    positions["Sensor"] = (0, 0)
                if win_hist:
                    positions["Histogram"] = (screen_w - win_hist.width, 0)
                if win_detect:
                    positions["Detect"] = ((screen_w - win_detect.width) // 2, screen_h - win_detect.height)
                positions = {
                    "Sensor": (0, 0),
                    "Histogram": (screen_w - win_hist.width, 0),
                    "Detect": ((screen_w - win_detect.width) // 2, screen_h - win_detect.height)
                }
                for title, (x, y) in positions.items():
                    common.safe_move_window(title, x, y)

                def sensor_keyboard_cb(key, scancode, action, mods):

                    nonlocal control_queue
                    nonlocal ai_control_queue
                    nonlocal recording
                    nonlocal current_obj_id
                    nonlocal ai_current_obj_id

                    system_time_us = time.time_ns() / 1000
                    if action != UIAction.RELEASE:
                        return
                    if key in [UIKeyEvent.KEY_ESCAPE, UIKeyEvent.KEY_Q]:
                        logger.info("Quit")
                        sensor_window.set_close_flag()
                        detect_window.set_close_flag()
                        his_window.set_close_flag()
                    if key == UIKeyEvent.KEY_S:
                        if recording:
                            logger.info(f"[KEYBOARD][S] Send END command of object {current_obj_id}")
                            recording = False
                            control_queue.put_nowait((current_obj_id, IRCommand.END, system_time_us))
                        else:
                            logger.info(f"[KEYBOARD][S] Send START command of object {current_obj_id}")
                            recording = True
                            current_obj_id += 1
                            control_queue.put_nowait((current_obj_id, IRCommand.START, system_time_us))
                    if key == UIKeyEvent.KEY_A:
                        ai_current_obj_id += 1
                        logger.info(f"[KEYBOARD][A]Send AI command of object {ai_current_obj_id}")
                        ai_control_queue.put_nowait((ai_current_obj_id, IRCommand.AI, system_time_us))

                # handle keyboard
                detect_window.set_keyboard_callback(sensor_keyboard_cb)
                sensor_window.set_keyboard_callback(sensor_keyboard_cb)
                his_window.set_keyboard_callback(sensor_keyboard_cb)

                # Start thread

                his_thread.start()
                event_to_frame.start()
                sensor_reader.start()
                normal_thread.start()
                ai_thread.start()
                visual_thread.start()

                while True:
                    EventLoop.poll_and_dispatch()
                    if not sensor_reader.is_alive():
                        logger.info("SensorReader thread has finished. Initiating shutdown.")
                        break

                    if sensor_window.should_close() or detect_window.should_close() or his_window.should_close():
                        break

                    try:
                        dis_img = display_img_queue.get(timeout=0.03)
                        if dis_img is not None:
                            sensor_window.show_async(dis_img)
                    except queue.Empty:
                        pass
                    except queue.Full:
                        pass
                    except Exception as e:
                        logger.error(e, exc_info=True)

                    try:
                        dis_his_img = display_his_queue.get(timeout=0.03)
                        if dis_his_img is not None:
                            his_window.show_async(dis_his_img)
                    except queue.Empty:
                        pass
                    except queue.Full:
                        pass
                    except Exception as e:
                        logger.error(e, exc_info=True)

                    try:
                        dis_heat_img = display_heat_queue.get(timeout=0.03)
                        if dis_heat_img is not None:
                            detect_window.show_async(dis_heat_img)
                    except queue.Empty:
                        pass
                    except queue.Full:
                        pass
                    except Exception as e:
                        logger.error(e, exc_info=True)
            finally:
                try:
                    sensor_window.__exit__(None, None, None)
                except Exception as e:
                    print(f"[WARNING] Error closing Sensor: {e}")
                try:
                    his_window.__exit__(None, None, None)
                except Exception as e:
                    print(f"[WARNING] Error closing Histogram: {e}")
                sensor_window = None
                his_window = None


    except Exception as ex:
        logger.error(f"Exception: {ex}")
        logger.error(ex, exc_info=True)

    finally:
        logger.info("Close threading...!!!")
        logger.info(f"Event Queue: {event_queue.qsize()}| Display Queue: {display_queue.qsize()} ")
        logger.info(f"control_queue: {control_queue.qsize()}| display_img_queue: {display_img_queue.qsize()} ")

        all_queues = [
            control_queue,
            event_queue,
            display_queue,
            display_img_queue,
            display_his_queue,
            normal_queue,
            ai_queue
        ]
        queue_names = [
            "control_queue",
            "event_queue",
            "display_queue",
            "display_img_queue",
            "display_his_queue",
            "normal_queue",
            "ai_queue"
        ]
        if sensor_reader.is_alive():
            logger.info("Stopping SensorReader...")
            sensor_reader.stop()
            sensor_reader.join(timeout=10.0)
            if sensor_reader.is_alive():
                logger.warning("SensorReader did not stop gracefully")
            else:
                logger.info("SensorReader stopped successfully")

        if event_to_frame.is_alive():
            logger.info("Stopping EventToFrame...")
            event_to_frame.stop()
            event_to_frame.join(timeout=10.0)
            if event_to_frame.is_alive():
                logger.warning("EventToFrame did not stop gracefully")
            else:
                logger.info("EventToFrame stopped successfully")

        his_thread.stop()
        his_thread.join(timeout=10)

        normal_thread.stop()
        normal_thread.join()

        ai_thread.stop()
        ai_thread.join(timeout=10)

        visual_thread.stop()
        visual_thread.join(timeout=10.0)
        io_handler.stop(timeout=10.0)

        # Step 4: Log final queue states
        logger.info("Final queue states:")
        for i, (q, name) in enumerate(zip(all_queues, queue_names)):
            try:
                size = q.qsize()
                logger.info(f"  {name}: {size} items")
            except Exception as e:
                logger.warning(f"  {name}: Could not get size - {e}")

        cleanup_gpu_resources()

        logger.info("Enhanced shutdown sequence completed!")
        logger.info("Close threading finished!!!")

    if client:
        client.send(
            screen=Screen.SCREEN_D_1,
            status_code="D021"
        )
        client.close()


if __name__ == '__main__':
    pipe_client = get_pipe_client()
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

            'learn_method',
            'overlap',
            'backbone',

            'm1_input_size',
            'm1_patch_size',
            'm1_weight_path',

            'm2_input_size',
            'm2_weight_path',
            'm2_patch_size',
            'combine_method',

            'heat_kernel_size',
            'heat_threshold',
            'heat_min_area',
            'heat_min_intensity',

            'export_dir',

            'show_image_window',
            'show_his_image_window',
            'image_master_path',
            'ratio_grid',
            'roi_master',
            'seg_threshold',
            'seg_padding',
            'seg_kernel_size',
            'mask_his_cut_flag'
        ]
        common.load_with_env(args, app_config, attributes)
        run(pipe_client, args)
    except Exception as ex:
        logger.error(ex, exc_info=True)
        if pipe_client:
            pipe_client.send(
                screen=Screen.SCREEN_D_1,
                status_code=StatusCode.ERROR_EXCEPTION,
                message=str(ex)
            )
        traceback.print_exc()
    finally:
        logger.info("Done")
        sys.exit(0)
