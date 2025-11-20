import queue
import threading
import time
from typing import List, Optional

import numpy as np

from app.config import app_config
from app.core.constants import DEFAULT_MAX_EVENTS
from app.core.datatypes import EventData, ObjectData, OptimizedHisConfig
from app.core.enums import ObjectCommand, IRCommand
from app.core.loggers import get_app_logger
from app.event_processing.async_shm_publishing import SHMPublishingMixin
from app.event_processing.base.op_histogram import OptimizedHistogramAccumulator

logger = get_app_logger()

MAX_BATCH_EVENTS = DEFAULT_MAX_EVENTS
MAX_BATCH_ITEMS = 500


class HistogramAccThread(SHMPublishingMixin, threading.Thread):

    def __init__(self,
                 config: OptimizedHisConfig,
                 acc_queue: queue.Queue,
                 normal_queue: queue.Queue):
        super().__init__(daemon=True, name="HistogramAccThread")
        self.config = config
        self.accumulator = OptimizedHistogramAccumulator(config)
        self.acc_queue = acc_queue
        self.normal_queue = normal_queue
        self._stop_event = threading.Event()
        self.obj_activates = {}
        self.obj_activates_lock = threading.RLock()

        self.event_buffer = np.empty(MAX_BATCH_EVENTS, dtype=[
            ('x', np.float32), ('y', np.float32),
            ('p', np.float32), ('t', np.float64)
        ])
        self.offset_buffer = np.empty(MAX_BATCH_EVENTS, dtype=np.int32)
        logger.info(f"Pre-allocated batch buffers for {MAX_BATCH_EVENTS:,} events")
        logger.info(f"[HistogramAccThread] Config: max_events={MAX_BATCH_EVENTS:}| Max items={MAX_BATCH_ITEMS}")

        if app_config.debug:
            self._init_shm_publisher(
                shm_name="evs_hist_shm",
                throttle_ms=1000
            )

    def _warm_up(self):
        logger.info("Warming up JIT-compiled functions...")
        try:
            # Warm up the new true batch kernel
            dummy_events = np.zeros(MAX_BATCH_EVENTS, dtype=[('x', '<u2'), ('y', '<u2'), ('p', 'i1'), ('t', '<i8')])
            dummy_correction_offsets = np.zeros(MAX_BATCH_EVENTS, dtype=np.int32)
            dummy_base_offset = 0
            s_time = time.perf_counter()
            for i in range(5):
                self.accumulator.process_true_batch_async(dummy_events, dummy_correction_offsets, dummy_base_offset, i)
            self.accumulator.clear()
            e_time = time.perf_counter()
            process_time = (e_time - s_time) * 1000
            logger.info(f"[HisThread]JIT Warm-up complete with {process_time:2f} ms.")
        except Exception as e:
            logger.error(f"An error occurred during JIT warm-up: {e}", exc_info=True)

    def start(self):
        self._warm_up()
        super().start()

    def run(self):
        """
        Main thread loop. Implements batch processing of events from the queue.
        """
        logger.info(f"Starting Histogram Accumulator")
        pending_item: Optional[EventData] = None
        while not self._stop_event.is_set():
            try:
                # Block and wait for the first item to start a batch
                if pending_item:
                    first_item = pending_item
                    pending_item = None
                else:
                    first_item = self.acc_queue.get(timeout=0.02)
                    if first_item is None:  # Tín hiệu dừng
                        break

                initial_events = 0
                if (first_item.state == ObjectCommand.RECORD and first_item.events is not None):
                    initial_events = len(first_item.events)

                if initial_events > MAX_BATCH_EVENTS:
                    logger.error(f"Single EventData item with {initial_events:,} events exceeds buffer "
                                 f"capacity of {MAX_BATCH_EVENTS:,}. Discarding this item to prevent crash.")
                    continue

                # --- Batching Logic ---
                batch = [first_item]
                batch_event_count = initial_events
                if (first_item.state == ObjectCommand.RECORD and
                        first_item.events is not None):
                    batch_event_count += len(first_item.events)

                # Consume more items from the queue without blocking
                while len(batch) < MAX_BATCH_ITEMS:
                    try:
                        event_data = self.acc_queue.get_nowait()
                        if event_data is None:
                            self.acc_queue.put(None)
                            break

                        item_events = 0
                        if (event_data.state == ObjectCommand.RECORD and
                                event_data.events is not None):
                            item_events = len(event_data.events)
                        if batch_event_count + item_events > MAX_BATCH_EVENTS:
                            pending_item = event_data
                            break
                        batch.append(event_data)
                        batch_event_count += item_events
                    except queue.Empty:
                        # Queue is empty, so we process the current batch
                        break

                if batch:
                    logger.debug(
                        f"Processing batch: {len(batch)} items, "
                        f"{batch_event_count:,} events"
                    )
                    self._process_event_batch(batch)

            except queue.Empty:
                # This is expected if no events arrive within the timeout
                pass
            except Exception as ex:
                logger.error(f"Error in main loop: {ex}", exc_info=True)

            if app_config.debug:
                self._publish_histogram_async()

        logger.info("Queue draining started...")
        if pending_item:
            self._process_event_batch([pending_item])
        self.processing_remain_queue()
        logger.info("Close processing")

    def _process_event_batch(self, batch: List[EventData]):

        record_items = [item for item in batch if
                        item.state == ObjectCommand.RECORD and item.events is not None and len(item.events) > 0]
        commands = [item for item in batch if item.state != ObjectCommand.RECORD]

        # 1. Prepare and process the true batch for all RECORD events
        if record_items:
            obj_id = batch[0].obj_id
            base_y_offset = self.accumulator.cumulative_y_offset_px
            with self.obj_activates_lock:
                if obj_id not in self.obj_activates:
                    logger.error(f"Object {obj_id} not initialized!")
                    # Process commands anyway
                    for event_data in commands:
                        self._process_command(event_data)
                    return
                object_start_us = self.obj_activates[obj_id].ev_obj_ir_t1
            total_events = sum(len(item.events) for item in record_items)
            offset = 0
            for item in record_items:
                n_events = len(item.events)
                try:
                    self.event_buffer['x'][offset:offset + n_events] = item.events['x']
                    self.event_buffer['y'][offset:offset + n_events] = item.events['y']
                    self.event_buffer['p'][offset:offset + n_events] = item.events['p']
                    self.event_buffer['t'][offset:offset + n_events] = item.events['t']
                except Exception as e:
                    logger.error(
                        f"Error copying events at offset {offset}, n_events={n_events}: {e}",
                        exc_info=True
                    )
                    continue

                offset += n_events

            events_view = self.event_buffer[:total_events]
            event_timestamps = events_view['t']
            time_deltas_us = event_timestamps - object_start_us
            final_y_offsets = time_deltas_us / self.accumulator.time_us_per_pixel
            self.offset_buffer[:total_events] = final_y_offsets.astype(np.int32)
            offsets_view = self.offset_buffer[:total_events]

            if not events_view.flags['C_CONTIGUOUS']:
                events_view = np.ascontiguousarray(events_view)
            if not offsets_view.flags['C_CONTIGUOUS']:
                offsets_view = np.ascontiguousarray(offsets_view)

            max_events_per_gpu_submit = self.accumulator.config.max_events

            for i in range(0, total_events, max_events_per_gpu_submit):
                start_idx = i
                end_idx = min(i + max_events_per_gpu_submit, total_events)

                events_slice = events_view[start_idx:end_idx]
                offsets_slice = offsets_view[start_idx:end_idx]

                if len(events_slice) == 0:
                    continue

                max_retries = 10  # Reduce max retries
                retry_delay = 0.01  # Start with 10ms
                for retry in range(max_retries):

                    if self.accumulator.process_true_batch_async(
                            events_slice,
                            offsets_slice,
                            base_y_offset,
                            object_start_us
                    ):
                        if retry > 0:
                            logger.warning(f"GPU slice submitted successfully after {retry} retries.")
                        break

                    if self._stop_event.is_set():
                        logger.warning("Stopping GPU submission due to shutdown signal")
                        break

                    time.sleep(retry_delay)
                    retry_delay = min(retry_delay * 2, 1.0)
                    if retry == max_retries - 1:
                        logger.error("GPU submission failed after all retries")

        # 2. Process all commands in order, after submitting the draw calls
        for event_data in commands:
            self._process_command(event_data)

    def _process_command(self, event_data: EventData):
        ir_command = event_data.state
        obj_id = event_data.obj_id

        if ir_command == IRCommand.START:
            logger.info(f"[CMD_RECEIVED] Processing START for ObjID: {obj_id}")
            self._handle_start_command(event_data)

        elif ir_command == ObjectCommand.END:
            logger.info(f"[CMD_RECEIVED] Processing END for ObjID: {obj_id}")
            self._handle_end_command(event_data)
            self.process_and_export_object(obj_id)
            logger.info("[EXPORT] Done")

    def _handle_start_command(self, event_data: EventData):
        self.accumulator.clear()
        obj_id = event_data.obj_id
        sensor_timestamp_us = event_data.obj_ir_time
        evs_current_us = event_data.event_current_us
        with self.obj_activates_lock:
            if obj_id not in self.obj_activates:
                self.obj_activates[obj_id] = ObjectData(obj_id=obj_id)

            self.obj_activates[obj_id].obj_ir_t1 = sensor_timestamp_us
            self.obj_activates[obj_id].ev_obj_ir_t1 = evs_current_us

    def _handle_end_command(self, event_data: EventData):
        obj_id = event_data.obj_id
        sensor_timestamp_us = event_data.obj_ir_time
        evs_current_us = event_data.event_current_us
        with self.obj_activates_lock:
            if obj_id not in self.obj_activates:
                logger.warning(f"Received END for unknown object {obj_id}")
                return

            self.obj_activates[obj_id].obj_ir_t2 = sensor_timestamp_us
            self.obj_activates[obj_id].ev_obj_ir_t2 = evs_current_us

    def process_and_export_object(self, obj_id: int):
        with self.obj_activates_lock:
            if obj_id not in self.obj_activates:
                logger.warning(f"Object {obj_id} not found in active list")
                return

            obj_data: ObjectData = self.obj_activates[obj_id]

            if (obj_data.obj_ir_t1 is None or obj_data.obj_ir_t2 is None or
                    obj_data.ev_obj_ir_t1 is None or obj_data.ev_obj_ir_t2 is None):
                logger.warning(f"Object {obj_id} incomplete, skipping")
                return

        # Ensure all asynchronous drawing operations are complete before exporting.
        self.accumulator.wait_all_streams()

        obj_cut_start_us = obj_data.ev_obj_ir_t1
        obj_cut_end_us = obj_data.ev_obj_ir_t2
        obj_duration_us = obj_cut_end_us - obj_cut_start_us
        calculated_height = int(obj_duration_us / self.config.speed_setting.pixel_y)

        if obj_duration_us <= 0 or calculated_height <= 0:
            logger.warning(f"Skipping object {obj_id} due to invalid duration or height.")
            return

        start_offset_y = self.accumulator.get_stateless_offset_y(object_start_us=obj_data.ev_obj_ir_t1,
                                                                 target_us=obj_data.ev_obj_ir_t1)
        end_offset_y = self.accumulator.get_stateless_offset_y(object_start_us=obj_data.ev_obj_ir_t1,
                                                               target_us=obj_data.ev_obj_ir_t2)

        object_histogram = self.accumulator.get_histogram_object(start_offset_y, end_offset_y, wait=False)

        if app_config.debug:
            try:
                self._publish_histogram_async()
            except Exception as e:
                logger.warning(f"[SHM_PUBLISH_ERROR] Failed to publish to shared memory: {e}")

        try:
            logger.info(
                f"###OBJ_LIFECYCLE### [C] ObjID:{obj_id} GPU processing finished at Time:{time.time_ns() // 1_000_000}ms")
            self.normal_queue.put_nowait((obj_data, object_histogram))
            logger.info(f"[EXPORT_COMPLETE] Exported histogram for ObjID: {obj_id}")
        except Exception as ex:
            logger.error(f"Failed to put object {obj_id} to normal_queue: {ex}", exc_info=True)

    def processing_remain_queue(self):
        """
        Process all remaining items in the queue using the batching mechanism.
        """
        logger.info(f"Processing remaining {self.acc_queue.qsize()} items in queue")
        pending_item: Optional[EventData] = None

        while not self.acc_queue.empty():
            # Block and wait for the first item to start a batch
            if pending_item:
                first_item = pending_item
                pending_item = None
            else:
                first_item = self.acc_queue.get(timeout=0.02)
                if first_item is None:  # Tín hiệu dừng
                    break

            initial_events = 0
            if (first_item.state == ObjectCommand.RECORD and first_item.events is not None):
                initial_events = len(first_item.events)

            if initial_events > MAX_BATCH_EVENTS:
                logger.error(f"Single EventData item with {initial_events:,} events exceeds buffer "
                             f"capacity of {MAX_BATCH_EVENTS:,}. Discarding this item to prevent crash.")
                continue

            # --- Batching Logic ---
            batch = [first_item]
            batch_event_count = initial_events
            if (first_item.state == ObjectCommand.RECORD and
                    first_item.events is not None):
                batch_event_count += len(first_item.events)

            # Consume more items from the queue without blocking
            while len(batch) < MAX_BATCH_ITEMS:
                try:
                    event_data = self.acc_queue.get_nowait()
                    if event_data is None:
                        self.acc_queue.put(None)
                        break

                    item_events = 0
                    if (event_data.state == ObjectCommand.RECORD and
                            event_data.events is not None):
                        item_events = len(event_data.events)
                    if batch_event_count + item_events > MAX_BATCH_EVENTS:
                        pending_item = event_data
                        break
                    batch.append(event_data)
                    batch_event_count += item_events
                except queue.Empty:
                    # Queue is empty, so we process the current batch
                    break

            if batch:
                logger.debug(
                    f"Processing batch: {len(batch)} items, "
                    f"{batch_event_count:,} events"
                )
                self._process_event_batch(batch)

        if pending_item:
            self._process_event_batch([pending_item])

        logger.info("Queue processing finished.")

    def stop(self):
        """Set stop event to trigger graceful shutdown"""
        self._stop_event.set()
