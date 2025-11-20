import queue
import threading
import time
from typing import Optional, Tuple

import serial

from app.core.datatypes import IRSerialConfig
from app.core.enums import IRCommand
from app.core.loggers import get_app_logger

logger = get_app_logger()

# Constant
WAIT_SERIAL_OPEN_SECONDS = 1
UINT32_MAX = 0xFFFFFFFF


class IRListener(threading.Thread):

    def __init__(self,
                 config: IRSerialConfig,
                 ir_queue: queue.Queue):
        super().__init__(daemon=True, name=f"IR_Listener {config.port}")
        self.config = config
        self.ir_queue = ir_queue

        self._stop_event = threading.Event()
        self.poll_interval = config.poll_interval
        self.obj_id = 0
        self.serial = None
        self.prev_state = False

        self.potential_start_us = 0
        self.min_object_duration_us = config.min_obj_duration_ms * 1000
        self.max_object_duration_us = config.max_obj_duration_ms * 1000

        # Flag to track if a START command has already been sent for the current object.
        self.start_sent = False
        # Stores the timestamp from the last successful read from the sensor.
        self.last_check_timestamp_us = 0

        self.wait_serial_open_seconds = WAIT_SERIAL_OPEN_SECONDS

        self.init_serial()

    def init_serial(self):
        try:
            self.serial = serial.Serial(
                port=self.config.port,
                baudrate=self.config.baud_rate,
                timeout=0
            )
        except Exception as ex:
            self.serial = None
            logger.error(ex, exc_info=True)

    @staticmethod
    def _calculate_duration_us(end_us: int, start_us: int) -> int:
        """Calculates duration, correctly handling 32-bit timer overflow."""
        if end_us >= start_us:
            return end_us - start_us
        else:
            # Handle timer wraparound (overflow)
            return (UINT32_MAX - start_us) + end_us + 1

    def _get_ir_state_from_sensor(self) -> Tuple[Optional[bool], Optional[int]]:
        """Parses 'state,timestamp_us' from serial and returns them."""
        line = self.serial.readline()
        if line:
            try:
                parts = line.decode('utf-8').strip().split(',')
                if len(parts) == 2:
                    state = bool(int(parts[0]))
                    timestamp_us = int(parts[1])
                    return state, timestamp_us
            except (ValueError, IndexError, UnicodeDecodeError) as e:
                logger.warning(f"Could not parse serial data: {line}, Error: {e}")

        return None, None

    def _check_timeout_and_send_end(self, current_timestamp_us: int):
        """
        Checks if the object has been present for too long (i.e., the signal has been ON).
        If the duration exceeds max_object_duration_us, it automatically sends an END command.
        """
        if self.potential_start_us > 0 and not self.start_sent:
            # The signal is ON, but we haven't confirmed it's a valid object yet (START not sent).
            # No need to check for a timeout here, as we haven't even sent a START command.
            return

        if self.potential_start_us > 0 and self.start_sent:
            # A START command has been sent; now check if the object is exceeding the maximum duration.
            duration_us = self._calculate_duration_us(current_timestamp_us, self.potential_start_us)

            if duration_us >= self.max_object_duration_us:
                # Timeout detected - automatically send the END command.
                logger.warning(
                    f"[TIMEOUT] Object {self.obj_id} exceeded max duration "
                    f"({duration_us / 1000:.2f} ms). Auto-sending END."
                )

                end_msg = (self.obj_id, IRCommand.END, current_timestamp_us)
                self._send_to_queue(end_msg)
                logger.info(
                    f"IR_{self.config.port}: Auto-sent END for obj {self.obj_id} "
                    f"at sensor time {current_timestamp_us}"
                )

                # Reset the state for the next object.
                self.potential_start_us = 0
                self.start_sent = False

    def run(self):
        logger.info(f"IR Listener with {self.config.port} started")
        while not self._stop_event.is_set():
            if self.serial is None:
                time.sleep(WAIT_SERIAL_OPEN_SECONDS)
                continue

            current_state, sensor_timestamp_us = self._get_ir_state_from_sensor()

            if current_state is not None:
                # Update the last known timestamp from the sensor.
                self.last_check_timestamp_us = sensor_timestamp_us

                # --- Edge Detection Logic ---
                is_rising_edge = (current_state is True and self.prev_state is False)
                is_falling_edge = (current_state is False and self.prev_state is True)

                if is_rising_edge:
                    # Rising edge detected (signal turned ON).
                    self.potential_start_us = sensor_timestamp_us
                    self.start_sent = False  # Reset flag for the new potential object.
                    logger.info(f"[DEBOUNCE] Potential START detected at sensor time: {sensor_timestamp_us}")

                elif is_falling_edge:
                    # Falling edge detected (signal turned OFF).
                    if self.potential_start_us > 0:
                        duration_us = self._calculate_duration_us(sensor_timestamp_us, self.potential_start_us)
                        logger.info(f"[DEBOUNCE] Pulse ended. Duration: {duration_us / 1000:.2f} ms")

                        if duration_us < self.min_object_duration_us:
                            # DEBOUNCE/NOISE HANDLING: The pulse was shorter than the minimum required duration. Ignore it.
                            logger.info(
                                f"[DEBOUNCE] Pulse IGNORED (too short: {duration_us / 1000:.2f} ms < "
                                f"{self.min_object_duration_us / 1000:.2f} ms). Waiting for next signal."
                            )

                        elif duration_us >= self.max_object_duration_us:
                            # The pulse was very long; it might have already been handled by the timeout logic.
                            if self.start_sent:
                                # If START was already sent, the timeout handler should have also sent an END.
                                # Just log this falling edge as the end of a long event.
                                logger.info(
                                    f"[DEBOUNCE] Long pulse ended (already handled by timeout). "
                                    f"Duration: {duration_us / 1000:.2f} ms"
                                )
                            else:
                                # If START was never sent (e.g., a very long pulse), send both START and END now.
                                logger.warning(
                                    f"[DEBOUNCE] Very long pulse detected "
                                    f"({duration_us / 1000:.2f} ms). Sending START+END."
                                )
                                self.obj_id += 1

                                start_msg = (self.obj_id, IRCommand.START, self.potential_start_us)
                                self._send_to_queue(start_msg)
                                logger.info(
                                    f"IR_{self.config.port}: Sent START for obj {self.obj_id} "
                                    f"at sensor time {self.potential_start_us}"
                                )

                                end_msg = (self.obj_id, IRCommand.END, sensor_timestamp_us)
                                self._send_to_queue(end_msg)
                                logger.info(
                                    f"IR_{self.config.port}: Sent END for obj {self.obj_id} "
                                    f"at sensor time {sensor_timestamp_us}"
                                )

                        else:
                            # VALID OBJECT DETECTED: min_duration <= duration < max_duration
                            if not self.start_sent:
                                self.obj_id += 1

                                start_msg = (self.obj_id, IRCommand.START, self.potential_start_us)
                                self._send_to_queue(start_msg)
                                logger.info(
                                    f"IR_{self.config.port}: Sent START for obj {self.obj_id} "
                                    f"at sensor time {self.potential_start_us}"
                                )

                                self.start_sent = True

                            # Then, send the END command.
                            end_msg = (self.obj_id, IRCommand.END, sensor_timestamp_us)
                            self._send_to_queue(end_msg)
                            logger.info(
                                f"IR_{self.config.port}: Sent END for obj {self.obj_id} "
                                f"at sensor time {sensor_timestamp_us}"
                            )

                    # Reset state variables to be ready for the next object.
                    self.potential_start_us = 0
                    self.start_sent = False

                else:
                    # No edge change, but we might be in the middle of a pulse.
                    if current_state is True and self.potential_start_us > 0:
                        # The signal is currently ON.
                        duration_us = self._calculate_duration_us(sensor_timestamp_us, self.potential_start_us)

                        # If the signal has been ON for long enough to be a valid object,
                        # and we haven't sent START yet, send it now.
                        if duration_us >= self.min_object_duration_us and not self.start_sent:
                            self.obj_id += 1

                            start_msg = (self.obj_id, IRCommand.START, self.potential_start_us)
                            self._send_to_queue(start_msg)
                            logger.info(
                                f"IR_{self.config.port}: Sent START for obj {self.obj_id} "
                                f"at sensor time {self.potential_start_us} "
                                f"(confirmed after {duration_us / 1000:.2f} ms)"
                            )

                            self.start_sent = True

                        # Also, check for a potential timeout.
                        self._check_timeout_and_send_end(sensor_timestamp_us)

                self.prev_state = current_state

            time.sleep(self.poll_interval)

        logger.info(f"IR Listener with {self.config.port} ended")

    def _send_to_queue(self, message):
        try:
            self.ir_queue.put_nowait(message)
        except Exception as ex:
            logger.error(ex, exc_info=True)

    def stop(self):
        self._stop_event.set()
