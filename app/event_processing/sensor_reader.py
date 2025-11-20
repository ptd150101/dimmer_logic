import queue
import threading
import time
from typing import Optional, Tuple, List

import numpy as np

from app.core.datatypes import SensorReaderConfig, EventData, QueueMetrics
from app.core.enums import ObjectCommand, IRType, IRCommand, SensorState
from app.core.loggers import get_app_logger
from app.hardware.event_sensor.algo import ActivitySTCFilter, ROIFilterAlgo
from app.hardware.event_sensor.prophesee import Sensor
from app.utils import common

logger = get_app_logger()


class SensorReader(threading.Thread):
    """
    Optimized sensor reader with:
    - Dual queue system (commands + data)
    - Better queue management
    - Performance monitoring
    - Reduced latency
    """

    def __init__(self,
                 config: SensorReaderConfig,
                 ir_queue: queue.Queue,
                 acc_queue: queue.Queue,
                 dis_queue: queue.Queue,
                 command_queue: Optional[queue.Queue] = None):
        super().__init__(daemon=True, name="OptimizedSensorReader")

        self.config = config

        # Initialize sensor
        self.sensor = self._initialize_sensor()
        self.width, self.height = self.sensor.camera_size()
        self._init_sensor_filter()

        # Event buffers
        self.event_buffer = ActivitySTCFilter.get_empty_output_buffer()
        self.roi_event_buffer = ActivitySTCFilter.get_empty_output_buffer()

        # Queues
        self.ir_queue = ir_queue  # Input: IR commands
        self.acc_queue = acc_queue  # Output: Data events
        self.command_queue = command_queue or queue.Queue()  # Output: Commands (high priority)
        self.dis_queue = dis_queue  # Output: Display

        # Thread control
        self._stop_event = threading.Event()

        # Data type for accumulator
        self.accumulator_dtype = [
            ('x', np.float32),
            ('y', np.float32),
            ('p', np.float32),
            ('t', np.float64)
        ]

        # State management
        self.current_obj_id = 0
        self.state = SensorState.NOT_RUNNING
        self.recording = False
        self._sequence_counter = 0

        # Performance monitoring
        self.metrics = QueueMetrics()
        self.last_metrics_log = time.time()

        self.event_batch_size = config.events_batch_size
        self.event_buffer_gpu = np.empty((self.event_batch_size,), dtype=self.accumulator_dtype)
        self.batch_time_us: List[int] = []
        self.current_batch_event_count = 0

        self._display_buffer = np.empty(shape=(self.event_batch_size,), dtype=self.accumulator_dtype)

        logger.info(f"[Sensor Reader]Init with config batch event {config.events_batch_size}")

    def _initialize_sensor(self) -> Sensor:
        """Initialize the event sensor"""
        sensor = Sensor()
        sensor.load_device(self.config.raw_path, self.config.use_sensor)

        if self.config.bias_path:
            biases = common.load_bias_from_file(self.config.bias_path)
            logger.info(f"Setting bias: {biases}")
            sensor.set_bias_setting(biases)

        return sensor

    def _init_sensor_filter(self):
        """Initialize sensor filters"""
        self.roi_filter_algo = None

        if self.config.roi_setting:
            roi_data = common.convert_to_device_roi(self.config.roi_setting)
            if roi_data:
                roi_window = Sensor.convert_to_window(roi_data)
                self.sensor.set_window(roi_window, True)

                if not self.config.use_sensor:
                    self.roi_filter_algo = ROIFilterAlgo(roi_data)

        self.filter_algo = ActivitySTCFilter.init_filter_algo(
            self.width,
            self.height,
            self.config.delta_t,
            self.config.sensor_filter_threshold,
            self.config.sensor_filter
        )

    def _init_event_stream(self):
        """Initialize event stream from sensor"""
        if self.sensor is not None:
            self.mv_it = self.sensor.event_iterations(self.config.delta_t)
        else:
            logger.error("Sensor not initialized")
            self.mv_it = None

    @property
    def camera_size(self) -> Tuple[int, int]:
        """Get camera dimensions"""
        return self.width, self.height

    def start(self):
        """Start the sensor reader thread"""
        self._init_event_stream()
        super().start()

    def run(self):
        """Main processing loop - optimized version"""
        logger.info("Optimized Camera Reader started")

        if not self.mv_it:
            logger.error("Event iterator not initialized. Thread will exit.")
            return

        try:
            for events in self.mv_it:
                if self._stop_event.is_set():
                    break

                # Get current timestamp
                current_event_us = self.mv_it.get_current_time()

                # Process events through filters
                event_numpy = self._filter_events(events)

                # Handle IR commands (high priority)
                self._handle_ir_commands(current_event_us, event_numpy)

                # Send data events if recording
                if self.recording:
                    n = len(event_numpy)
                    if n > 0:
                        # If incoming chunk > batch size, split into multiple writes
                        start_idx = 0
                        while start_idx < n:
                            space_left = self.event_batch_size - self.current_batch_event_count
                            if space_left == 0:
                                self._flush_event_batch()
                                self.batch_start_time_us = current_event_us
                                space_left = self.event_batch_size

                            chunk_len = min(space_left, n - start_idx)
                            chunk = event_numpy[start_idx:start_idx + chunk_len]
                            # Ensure dtype matches buffer
                            if chunk.dtype != self.event_buffer_gpu.dtype:
                                chunk = chunk.astype(self.event_buffer_gpu.dtype, copy=False)

                            target_slice = slice(self.current_batch_event_count,
                                                 self.current_batch_event_count + chunk_len)
                            self.event_buffer_gpu[target_slice] = chunk
                            self.current_batch_event_count += chunk_len
                            self.batch_time_us.append(current_event_us)

                            start_idx += chunk_len

                            if self.current_batch_event_count >= self.event_batch_size:
                                self._flush_event_batch()

                # Update display queue
                self._update_display_queue(event_numpy)

                # Log metrics periodically
                self._log_metrics_if_needed()

        except Exception as ex:
            logger.error(f"Error in sensor reader loop: {ex}", exc_info=True)
        finally:
            self._shutdown()

    def _filter_events(self, events: np.ndarray) -> np.ndarray:
        """Apply configured filters to events"""
        if len(events) > 0:
            # Apply activity filter
            self.filter_algo.process_events(events, self.event_buffer)

            # Apply ROI filter if configured
            if self.roi_filter_algo is not None:
                self.roi_filter_algo.process_event(
                    self.event_buffer,
                    self.roi_event_buffer
                )
                return self.roi_event_buffer.numpy()
            else:
                return self.event_buffer.numpy()
        else:
            return events

    def _flush_event_batch(self):
        if not self.batch_time_us or not self.current_batch_event_count or not self.current_obj_id:
            return

        try:
            batched_events = self.event_buffer_gpu[:self.current_batch_event_count].copy()
            current_event_us = self.batch_time_us[-1]
            first_event_us = self.batch_time_us[0]
            event_data = EventData(
                obj_id=self.current_obj_id,
                state=ObjectCommand.RECORD,
                events=batched_events.astype(self.accumulator_dtype, copy=False),
                event_current_us=current_event_us,
                obj_ir_time=None,
                ir_source=IRType.OBJ,
                event_size=self.current_batch_event_count,
                sequence_num=self._sequence_counter,
                first_event_us=first_event_us,
            )
            event_data.enqueue_time = time.time()
            self.acc_queue.put(event_data)
            logger.info(
                f"[SensorReader][Obj {self.current_obj_id}] Flushed event batch: {self.current_batch_event_count}")
            self.metrics.total_sent += 1
            self._sequence_counter += 1

        except queue.Full:
            # This block should not be reached with a blocking put.
            # Kept for safety, but if this log appears, it indicates a deeper problem.
            dropped_events = self.current_batch_event_count
            self.metrics.dropped_data += dropped_events
            logger.error(f"CRITICAL: Data queue full, RECORD batch dropped for ObjID:{self.current_obj_id}. Events dropped: {dropped_events}")
        finally:
            self.batch_time_us.clear()
            self.current_batch_event_count = 0

    def _handle_command_queue(self, state: SensorState):
        try:
            self.command_queue.put_nowait(state)
        except queue.Full:
            pass

    def _handle_ir_commands(self, current_event_us: int, event_numpy: np.ndarray):
        """Handle IR commands with high priority"""
        try:
            # Non-blocking check for IR commands
            item = self.ir_queue.get_nowait()
            obj_id, ir_command_int, command_time = item

            # Create event data with command
            if ir_command_int == IRCommand.START:
                self._handle_start_command(
                    obj_id, command_time, current_event_us, event_numpy
                )
            elif ir_command_int == IRCommand.END:
                self._handle_end_command(
                    obj_id, command_time, current_event_us, event_numpy
                )
            else:
                logger.warning(f"Unknown IR command: {ir_command_int}")

        except queue.Empty:
            pass
        except Exception as ex:
            logger.error(f"Error handling IR command: {ex}", exc_info=True)

    def _handle_start_command(self, obj_id: int, command_time: int,
                              current_event_us: int, event_numpy: np.ndarray):
        """Handle START command"""
        logger.info(f"[LIFECYCLE] ObjID:{obj_id} START at {time.time_ns() // 1_000_000}ms")
        if self.recording:
            self._flush_event_batch()
        # Update state
        self.recording = True
        self.state = SensorState.RUNNING
        self._handle_command_queue(SensorState.RUNNING)
        self.current_obj_id = obj_id

        # Create command event
        event_data = EventData(
            obj_id=obj_id,
            state=ObjectCommand.START,
            obj_ir_time=command_time,
            event_current_us=current_event_us,
            ir_source=IRType.OBJ,
            events=event_numpy.astype(self.accumulator_dtype, copy=False),
            event_size=len(event_numpy),
            sequence_num=self._sequence_counter
        )

        # Add timestamp for latency tracking
        event_data.enqueue_time = time.time()

        try:
            self.acc_queue.put(event_data)
            self.metrics.total_sent += 1
            self._sequence_counter += 1
        except queue.Full:
            # This block should ideally not be reached with a blocking put,
            # but kept for safety in case of unexpected timeout behavior.
            self.metrics.dropped_data += 1
            logger.error(f"CRITICAL: Data queue full, START command dropped for ObjID:{obj_id}")

    def _handle_end_command(self, obj_id: int, command_time: int,
                            current_event_us: int, event_numpy: np.ndarray):
        """Handle END command"""
        logger.info(f"[LIFECYCLE] ObjID:{obj_id} END at {time.time_ns() // 1_000_000}ms")

        # Update state
        self.state = SensorState.NOT_RUNNING
        self._handle_command_queue(SensorState.NOT_RUNNING)
        if self.current_obj_id == obj_id:
            self._flush_event_batch()
        self.recording = False

        # Create command event
        event_data = EventData(
            obj_id=obj_id,
            state=ObjectCommand.END,
            obj_ir_time=command_time,
            event_current_us=current_event_us,
            ir_source=IRType.OBJ,
            events=event_numpy.astype(self.accumulator_dtype, copy=False),
            event_size=len(event_numpy),
            sequence_num=self._sequence_counter
        )

        # Add timestamp for latency tracking
        event_data.enqueue_time = time.time()

        try:
            self.acc_queue.put(event_data)
            self.metrics.total_sent += 1
            self._sequence_counter += 1
        except queue.Full:
            # This block should ideally not be reached with a blocking put,
            # but kept for safety in case of unexpected timeout behavior.
            self.metrics.dropped_data += 1
            logger.error(f"CRITICAL: Data queue full, END command dropped for ObjID:{obj_id}")

    def _send_data_events(self, current_event_us: int, event_numpy: np.ndarray):
        """Send data events to accumulator queue"""
        if len(event_numpy) == 0:
            return

        event_data = EventData(
            obj_id=self.current_obj_id,
            state=ObjectCommand.RECORD,
            events=event_numpy.astype(self.accumulator_dtype, copy=False),
            event_current_us=current_event_us,
            obj_ir_time=None,
            ir_source=IRType.OBJ,
            event_size=len(event_numpy),
            sequence_num=self._sequence_counter
        )

        # Try to send to data queue (non-blocking)
        try:
            self.acc_queue.put_nowait(event_data)
            self.metrics.total_sent += 1
            self._sequence_counter += 1
        except queue.Full:
            # Drop data events if queue is full (they're lower priority)
            self.metrics.dropped_data += 1
            if self.metrics.dropped_data % 100 == 1:  # Log every 100 drops
                logger.warning(f"Data queue full. Total dropped: {self.metrics.dropped_data}")

    def _update_display_queue(self, event_numpy: np.ndarray):
        """Update display queue with current events"""

        if event_numpy is None:
            message = (self.state, event_numpy)
        else:
            n = len(event_numpy)
            if (not hasattr(self, "_display_buffer") or
                    self._display_buffer.shape[0] < n or
                    self._display_buffer.dtype != event_numpy.dtype):
                size = max(self.event_batch_size, n)
                self._display_buffer = np.empty((size,), dtype=event_numpy.dtype)
            np.copyto(self._display_buffer[:n], event_numpy[:n])
            message = (self.state, self._display_buffer[:n].copy())
            if not hasattr(self, "_display_buffer"):
                self._display_buffer = np.empty((self.config.events_batch_size,), dtype=event_numpy.dtype)

        try:
            # Non-blocking put for display
            self.dis_queue.put_nowait(message)
        except queue.Full:
            # Drop oldest and retry
            try:
                self.dis_queue.get_nowait()
                self.dis_queue.put_nowait(message)
            except:
                pass  # Display is not critical

    def _log_metrics_if_needed(self):
        """Log performance metrics periodically"""
        now = time.time()
        if now - self.last_metrics_log > 10:  # Every 10 seconds
            self._log_metrics()
            self.last_metrics_log = now

    def _log_metrics(self):
        """Log current performance metrics"""
        # Update max queue depths
        data_depth = self.acc_queue.qsize()
        cmd_depth = self.command_queue.qsize()

        self.metrics.max_queue_depth = max(
            self.metrics.max_queue_depth,
            max(data_depth, cmd_depth)
        )

        # Log if there are any issues
        if (self.metrics.dropped_data > 0 or
                self.metrics.dropped_commands > 0 or
                data_depth > 100 or
                cmd_depth > 10):
            logger.info(f"""
                === Sensor Reader Metrics ===
                Total Sent: {self.metrics.total_sent:,}
                Dropped Data: {self.metrics.dropped_data}
                Dropped Commands: {self.metrics.dropped_commands}
                Current Data Queue: {data_depth}
                Current Cmd Queue: {cmd_depth}
                Max Queue Depth: {self.metrics.max_queue_depth}
            """)

    def _shutdown(self):
        """Graceful shutdown"""
        logger.info("Shutting down sensor reader...")

        # Send shutdown signals
        shutdown_count = 0

        # Shutdown display queue
        try:
            self.dis_queue.put_nowait(None)
            shutdown_count += 1
        except queue.Full:
            logger.warning("Could not send shutdown to display queue")

        # Shutdown data queue
        try:
            self.acc_queue.put_nowait(None)
            shutdown_count += 1
        except queue.Full:
            logger.error("Could not send shutdown to data queue")

        # Shutdown command queue
        try:
            self.command_queue.put_nowait(None)
            shutdown_count += 1
        except queue.Full:
            logger.error("Could not send shutdown to command queue")

        # Log final metrics
        self._log_metrics()

        logger.info(f"Sensor reader stopped. Sent {shutdown_count} shutdown signals")

    def stop(self):
        """Request thread to stop"""
        logger.info("Stop requested for sensor reader")
        self._stop_event.set()
