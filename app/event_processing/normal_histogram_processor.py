import queue
import struct
import threading
import time
from multiprocessing import shared_memory
from typing import Optional, List, Tuple

import cupy as cp
import cv2
import numpy as np
import torch
from cupyx.scipy.ndimage import zoom

from app.ai.pipelines.cut_processor import OptimizerSegmentHistogramGPU
from app.ai.pipelines.io_processor import AsyncIOHandler
from app.config import app_config
from app.core.constants import INT16_MAX_VALUE, DEFAULT_EXPORT_HIS_DIR
from app.core.datatypes import NormalHisConfig, ObjectData, IOTask
from app.core.enums import Screen
from app.core.loggers import get_app_logger
from app.pipe.client import NamedPipeClient
from app.utils import img_utils

logger = get_app_logger()


class GPUPostProcessor:

    def __init__(self, show_width, show_height):
        self.show_width = show_width
        self.show_height = show_height

    def process_on_gpu(self, his_16bit_gpu: cp.ndarray, obj_id: int):
        his_8bit_gpu = cp.clip(his_16bit_gpu / 256, 0, 255).astype(cp.uint8)

        h, w = his_8bit_gpu.shape
        scale_y = self.show_height / h
        scale_x = self.show_width / w
        resize_gpu = zoom(his_8bit_gpu, (scale_y, scale_x), order=0)  # Nearest

        resize_numpy = resize_gpu.get()

        color_cpu = cv2.applyColorMap(resize_numpy, cv2.COLORMAP_JET)

        cv2.putText(color_cpu, f"Object:{obj_id}", (30, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

        return color_cpu


class NormalHistogramThread(threading.Thread):

    def __init__(self,
                 config: NormalHisConfig,
                 normal_queue: queue.Queue,
                 his_queue: queue.Queue,
                 ai_queue: queue.Queue,
                 seg_process: OptimizerSegmentHistogramGPU,
                 client: Optional[NamedPipeClient] = None,
                 send_to_ai_flag: bool = False,
                 io_handler: Optional[AsyncIOHandler] = None):
        super().__init__(daemon=True, name="NormalHistogramThread")

        self._stop_event = threading.Event()
        ### Queue
        self.normal_queue = normal_queue
        self.his_queue = his_queue
        self.ai_queue = ai_queue
        ### Config
        self.his_zero_value = config.his_zero_value
        self.export_dir = config.export_dir or DEFAULT_EXPORT_HIS_DIR
        self.show_width = config.show_width
        self.show_height = config.show_height
        self.seg_process = seg_process
        self.client = client
        self.send_to_ai_flag = send_to_ai_flag
        self.mask_his_cut_flag = config.mask_his_cut_flag

        self.io_handler = io_handler or AsyncIOHandler(max_workers=4)
        self.io_handler.start()

        self.gpu_post_processor = GPUPostProcessor(
            show_width=self.show_width,
            show_height=self.show_height
        )
        self.file_label = config.file_label

    def run(self):
        while not self._stop_event.is_set():
            try:
                data = self.normal_queue.get(timeout=0.03)
                if data is None:
                    break
                object_data, obj_his_img = data
                if obj_his_img is None or obj_his_img.size == 0:
                    logger.warning(f"Object {object_data.obj_id} has an empty histogram. Skipping.")
                    continue
                self.execute_normal_histogram(object_data, obj_his_img)
            except queue.Empty:
                pass
            except Exception as e:
                logger.error(e, exc_info=True)
        self.execute_remaining_histogram()

    def execute_normal_histogram(self, object_data, obj_his_img):
        timings: List[Tuple[str, float]] = []
        overall_start_time = time.perf_counter()

        # --- GPU Synchronization ---
        t_sync_start = time.perf_counter()
        cp.cuda.Stream.null.synchronize()
        timings.append(("GPU Sync Wait", (time.perf_counter() - t_sync_start) * 1000))

        # --- Main Processing Steps ---
        t_norm_start = time.perf_counter()
        his_16bit = self._normalize_and_equalize_histogram(obj_his_img)
        timings.append(("Final Normalization", (time.perf_counter() - t_norm_start) * 1000))

        t_cut_start = time.perf_counter()
        if self.mask_his_cut_flag:
            obj_crop_img = self.seg_process.cut_histogram(his_16bit)
        else:
            obj_crop_img = his_16bit
        timings.append(("Cut Histogram", (time.perf_counter() - t_cut_start) * 1000))

        # --- Final Logging ---
        overall_duration_ms = (time.perf_counter() - overall_start_time) * 1000
        timings_log_str = " | ".join([f"{name}: {duration:.4f}ms" for name, duration in timings])
        logger.info(f"###PERF_BREAKDOWN### Total: {overall_duration_ms:.2f}ms | Original Shape: {obj_his_img.shape} | {timings_log_str}")

        # --- Downstream Processing (unchanged) ---
        if self.send_to_ai_flag:
            self._send_to_ai_queue(object_data, obj_crop_img)
        else:
            if self.export_dir:
                obj_crop_numpy = cp.asnumpy(obj_crop_img)
                self._schedule_save_histogram(object_data.obj_id, obj_crop_numpy, self.file_label)

            color_img = self.gpu_post_processor.process_on_gpu(obj_crop_img, object_data.obj_id)
            self._send_to_display_queue(color_img)

    def execute_remaining_histogram(self):
        while not self.normal_queue.empty():
            try:
                data = self.normal_queue.get(timeout=0.03)
                if data is None:
                    break
                object_data, obj_his_img = data
                if obj_his_img is None or obj_his_img.size == 0:
                    logger.warning(f"Object {object_data.obj_id} has an empty histogram. Skipping.")
                    continue
                self.execute_normal_histogram(object_data, obj_his_img)
            except queue.Empty:
                time.sleep(0.005)
            except Exception as e:
                logger.error(e, exc_info=True)

    def _send_to_display_queue(self, color_img):
        try:
            self.his_queue.put_nowait(color_img)
        except queue.Empty:
            pass
        except Exception as e:
            logger.error(f"   Exception: {e}")

    def _send_to_ai_queue(self, object_data: ObjectData, his_img: np.ndarray):
        try:
            self.ai_queue.put_nowait((object_data, his_img))
        except queue.Empty:
            pass
        except Exception as e:
            logger.error(f"   Exception: {e}")

    def _schedule_save_histogram(self, object_id: int, raw_histogram: np.ndarray, file_label: Optional[str] = None):
        """Schedule async IO task for saving histogram"""
        task = IOTask(
            task_type="save_and_send" if self.client else "save_histogram",
            object_id=object_id,
            data=raw_histogram.copy(),  # Copy to avoid race conditions
            metadata={
                "export_dir": self.export_dir,
                "client": self.client,
                "screen": f"{Screen.SCREEN_A_4} or {Screen.SCREEN_B_1_2} or {Screen.SCREEN_B_2}",
                "file_label": file_label,
            }
        )
        self.io_handler.submit_task(task, block=False)

    def _normalize_and_equalize_histogram(self, histogram_image):
        """
        Performs a robust, conditional normalization that handles both positive and negative event values,
        while always preserving `0` as black.
        """
        if histogram_image.size == 0:
            return cp.zeros(histogram_image.shape, dtype=cp.uint16)

        # Use percentile to get a robust min/max, ignoring extreme outliers
        min_val, max_val = cp.percentile(histogram_image, (0.1, 99.9))

        # Case 1: Negative values exist (e.g., on=+5, off=-5)
        if min_val < 0:
            # Mark original zeros with a special value guaranteed to be the new minimum
            marker_val = min_val - 1
            marked_image = cp.where(histogram_image == 0, marker_val, histogram_image)

            # Recalculate max_val on the marked image to get the true range
            max_val_marked = marked_image.max()
            
            # Linearly stretch from [marker_val, max_val_marked] to [0, 65535]
            # This makes `marker_val` (original zeros) the new black (0).
            range_val = max_val_marked - marker_val
            if range_val <= 0:
                return cp.zeros(histogram_image.shape, dtype=cp.uint16)

            normalized_image = (marked_image - marker_val) * (65535.0 / range_val)
            return normalized_image.astype(cp.uint16)

        # Case 2: All values are positive (e.g., on=+5, off=+1)
        else:
            # If max_val is 0, the image is all black, no normalization needed.
            if max_val == 0:
                return histogram_image.astype(cp.uint16)
            
            # Linearly stretch from [0, max_val] to [0, 65535]
            # This preserves black (0) and stretches the rest to the full range.
            normalized_image = (histogram_image / max_val) * 65535.0
            return normalized_image.astype(cp.uint16)

    def stop(self):
        self._stop_event.set()
