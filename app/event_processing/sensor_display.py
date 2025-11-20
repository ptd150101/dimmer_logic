import queue
import threading
import time
from typing import Optional

import cupy as cp
import numpy as np
from cupyx.scipy.ndimage import zoom

from app.core.datatypes import SensorDisplayParams
from app.core.enums import SensorState
from app.core.loggers import get_app_logger
from app.utils import img_utils

logger = get_app_logger()


class OptimizedSensorDisplayProcess:

    def __init__(self, params: SensorDisplayParams):
        self.sensor_width = params.sensor_width
        self.sensor_height = params.sensor_height
        self.on_value = params.on_value
        self.off_value = params.off_value
        self.total_pixels = self.sensor_width * self.sensor_height
        self.show_height = params.show_window_height
        self.show_width = params.show_window_width

        self.accumulation_buffer = cp.zeros(
            (self.sensor_height, self.sensor_width),
            dtype=cp.float32
        )
        self.normalized_buffer = cp.zeros(
            (self.sensor_height, self.sensor_width),
            dtype=cp.uint8
        )

        self.max_events_per_batch = 900000
        self.events_x_gpu = cp.empty(self.max_events_per_batch, dtype=cp.int32)
        self.events_y_gpu = cp.empty(self.max_events_per_batch, dtype=cp.int32)
        self.events_p_gpu = cp.empty(self.max_events_per_batch, dtype=cp.bool_)

    def ultra_fast_normalize_cupy(self, input_tensor):
        # Clear previous results
        self.normalized_buffer.fill(0)

        positive_mask = input_tensor > 0
        if not positive_mask.any():
            return self.normalized_buffer
        positive_vals = input_tensor[positive_mask]
        small_mask = positive_vals < 1.0
        log_vals = cp.where(
            small_mask,
            positive_vals * (1.0 - 0.5 * positive_vals + 0.3333333333333333 * positive_vals * positive_vals),
            cp.log1p(positive_vals)
        )

        normalized_vals = cp.clip(log_vals * 50.0, 0.0, 255.0).astype(cp.uint8)
        self.normalized_buffer[positive_mask] = normalized_vals

        return self.normalized_buffer

    def process_events(self, events: np.ndarray):
        n = len(events) if events is not None else 0
        if n == 0:
            return np.zeros((self.show_height, self.show_width), dtype=np.uint8)

        if n > self.max_events_per_batch:
            logger.warning(f"Batch {n} > MAX {self.max_events_per_batch}, truncating")
            n = self.max_events_per_batch
            events = events[:n]

        self.events_x_gpu[:n].set(events['x'].astype(np.int32))
        self.events_y_gpu[:n].set(events['y'].astype(np.int32))
        self.events_p_gpu[:n].set(events['p'].astype(np.bool_))

        indices = (
                self.events_y_gpu[:n] * self.sensor_width +
                self.events_x_gpu[:n]
        ).astype(cp.int32)
        values = cp.where(
            self.events_p_gpu[:n],
            self.on_value,
            self.off_value
        ).astype(cp.float32)

        self.accumulation_buffer.fill(0)
        result = cp.bincount(indices, weights=values, minlength=self.total_pixels)

        self.accumulation_buffer.ravel()[:self.total_pixels] = result[:self.total_pixels]

        normalized = self.ultra_fast_normalize_cupy(self.accumulation_buffer)

        h, w = normalized.shape
        scale_y = self.show_height / h
        scale_x = self.show_width / w
        resize_gpu = zoom(normalized, (scale_y, scale_x), order=0)
        result_cpu = resize_gpu.get()
        return result_cpu


class SensorDisplayThread(threading.Thread):

    def __init__(self,
                 config: SensorDisplayParams,
                 display_queue: queue.Queue,
                 sensor_window_queue: queue.Queue,
                 command_queue: queue.Queue):
        super().__init__(daemon=True, name="SensorDisplayThread")
        self.config = config
        self.display_queue = display_queue
        self.sensor_window_queue = sensor_window_queue
        self.command_queue = command_queue
        self.display_processor = OptimizedSensorDisplayProcess(config)

        self._stop_event = threading.Event()
        self.state = SensorState.NOT_RUNNING

    def run(self):
        logger.info("Starting SensorDisplayThread")
        while not self._stop_event.is_set():
            try:
                items = self.display_queue.get(timeout=0.003)
                if items is None:
                    break
                _, events = items
                s_time = time.perf_counter()
                self.handle_command_queue()
                original_img = self.display_processor.process_events(events)
                original_img = img_utils.draw_text_in_image(original_img,
                                                            self.state,
                                                            text_color=(0, 0, 255),
                                                            copy=False)
                self._handle_to_sensor_window(original_img)
                e_time = time.perf_counter()
                # logger.info(f"[SensorReader]Processed {len(events)} events in {e_time - s_time:.2f} ms", )

            except queue.Empty:
                pass
        self._handle_to_sensor_window(None)
        logger.info("SensorDisplayThread queue is empty")

    def handle_command_queue(self):
        try:
            state = self.command_queue.get(timeout=0.0002)
            self.state = state
        except queue.Empty:
            pass

    def _handle_to_sensor_window(self, image: Optional[np.ndarray] = None):
        if image is not None:
            event_copy = image
        else:
            event_copy = None
        try:
            self.sensor_window_queue.put_nowait(event_copy)
        except queue.Full:
            ## Clear old event in queue
            try:
                self.sensor_window_queue.get_nowait()
            except queue.Empty:
                pass
            ## Put event to queue
            try:
                self.sensor_window_queue.put_nowait(event_copy)
            except queue.Full:
                pass

        except Exception as e:
            logger.error(e, exc_info=True)

    def stop(self):
        self._stop_event.set()
