import queue
import threading
import time

from app.core.datatypes import LampConfig, IRSerialConfig
from app.core.enums import IRCommand, DefectType
from app.core.loggers import get_app_logger
from app.hardware.serial_devices.ir_triggers import IRListener
from app.hardware.serial_devices.lamp_triggers import LampTriggers

logger = get_app_logger()

TIME_INTERVAL_SECONDS = 0.005


class LampProcessor(threading.Thread):
    def __init__(self,
                 lamp_control_queue: queue.Queue,
                 lamp_queue: queue.Queue,
                 config: LampConfig):
        super().__init__(name="Lamp Processor", daemon=True)
        ### queue
        self.lamp_queue = lamp_queue
        self.lamp_control_queue = lamp_control_queue
        self.lamp_signal_queue = queue.Queue()

        self.config = config
        # Port
        self.ir_port = config.ir_port
        self.lamp_port = config.lamp_port
        self.baud_rate = config.baud_rate

        ### IR
        ir_config = IRSerialConfig(
            port=config.ir_port,
            baud_rate=config.baud_rate
        )
        self.ir_listener = IRListener(
            ir_config,
            self.lamp_control_queue,
        )
        ### Lamp
        self.lamp_trigger = LampTriggers(
            self.lamp_port,
            self.lamp_signal_queue
        )
        self._stop_event = threading.Event()

        ### Data
        self.activate_objects = {}
        self.processed_ids = []

    def start(self):
        self.lamp_trigger.start()
        self.ir_listener.start()
        super().start()

    def run(self):
        while not self._stop_event.is_set():
            self.collect_lamp_queue()
            self.handle_ir_queue()
            time.sleep(TIME_INTERVAL_SECONDS)

    def collect_lamp_queue(self):
        try:
            item = self.lamp_queue.get(timeout=0.002)
            obj_id, label = item
            self.activate_objects[obj_id] = label
        except queue.Empty:
            pass

    def handle_ir_queue(self):
        try:
            command_data = self.lamp_control_queue.get(timeout=0.002)
            obj_id, ir_command, current_timestamp_us = command_data
            if ir_command in [IRCommand.START, IRCommand.END, IRCommand.AI]:
                if obj_id not in self.processed_ids:
                    if obj_id not in self.activate_objects.keys():
                        logger.warning(f"[Lamp Thread] Object {obj_id} not process done")
                    else:
                        label = self.activate_objects[obj_id]
                        self._send_signal_lamp(obj_id, label)
                        self.processed_ids.append(obj_id)

        except queue.Empty:
            pass

    def _send_signal_lamp(self, obj_id: int, label: int):
        command, color = self.setting_color(label)
        message = (command, (color, obj_id))
        self.lamp_signal_queue.put_nowait(message)

    @staticmethod
    def setting_color(label: int):
        if label == DefectType.NG:
            command = 'SET_COLOR'
            color = 'R'
        else:
            command = 'SET_COLOR'
            color = 'G'
        return command, color

    def stop(self):
        self._stop_event.set()
        try:
            if self.lamp_trigger:
                logger.info("[Lamp Thread] Stopping lamp_trigger...")
                self.lamp_trigger.stop()
                self.lamp_trigger.join(timeout=2.0)
                if self.lamp_trigger.is_alive():
                    logger.warning("[Lamp Thread] lamp_trigger did not stop within timeout")
                else:
                    logger.info("[Lamp Thread] lamp_trigger stopped")
        except Exception as e:
            logger.error(f"[Lamp Thread] Error stopping lamp_trigger: {e}")

        try:
            if self.ir_listener:
                logger.info("[Lamp Thread] Stopping ir_listener...")
                self.ir_listener.stop()
                self.ir_listener.join(timeout=2.0)
                if self.ir_listener.is_alive():
                    logger.warning("[Lamp Thread] ir_listener did not stop within timeout")
                else:
                    logger.info("[Lamp Thread] ir_listener stopped")
        except Exception as e:
            logger.error(f"[Lamp Thread] Error stopping ir_listener: {e}")

        logger.info("[Lamp Thread] LampProcessor stopped successfully")
