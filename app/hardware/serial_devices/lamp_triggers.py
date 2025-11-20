import queue
import threading
import time
from typing import Optional

import serial
from serial import SerialException

from app.core.loggers import get_app_logger

logger = get_app_logger()
ACK = 0x06
NAK = 0x15
SERIAL_KW = dict(
    baudrate=9600,
    bytesize=serial.EIGHTBITS,
    parity=serial.PARITY_NONE,
    stopbits=serial.STOPBITS_ONE,
    timeout=10.0,
    write_timeout=10.0,
    xonxoff=False,
    rtscts=False,
    dsrdtr=False,
)


class PHE3FB3:

    def __init__(self, port: str):
        self.port_name = port
        self.ser: Optional[serial.Serial] = None

    def open(self):
        if self.ser and self.ser.is_open:
            return
        logger.info(f"Opening port {self.port_name}...")
        self.ser = serial.Serial(self.port_name, **SERIAL_KW)
        logger.info(f"Opened port {self.port_name}.")

    def close(self):
        if self.ser and self.ser.is_open:
            try:
                logger.info(f"Closing port {self.port_name}...")
                self.ser.close()
                logger.info(f"Closed port {self.port_name}.")
            except Exception as e:
                logger.warning(f"Have error when close port {self.port_name}: {e}")
        self.ser = None

    def _ensure_open(self):
        if not self.ser or not self.ser.is_open:
            raise SerialException(f"Port {self.port_name} not open")

    @staticmethod
    def _frame(cmd: str, data: str = "", id2: str = "??") -> bytes:
        assert len(id2) == 2 and isinstance(id2, str)
        assert len(cmd) == 1 and isinstance(cmd, str)
        frame = f"@{id2}{cmd}{data}!".encode("ascii")
        return frame

    def _txrx_ack(self, frame: bytes) -> str:
        self._ensure_open()
        self.ser.reset_input_buffer()
        self.ser.write(frame)
        self.ser.flush()
        b = self.ser.read(1)
        if not b:
            return "TIMEOUT"
        code = b[0]
        if code == ACK:
            return "ACK"
        if code == NAK:
            return "NAK"
        return f"UNKNOWN(0x{code:02X})"

    def clear_all(self) -> str:
        frame = self._frame("C")
        return self._txrx_ack(frame)

    def set_single_color(self, color: str) -> str:
        color = color.upper()
        r = "1" if color == "R" else "0"
        y = "1" if color == "Y" else "0"
        g = "1" if color == "G" else "0"
        data = f"{r}{y}{g}00" + "0"
        frame = self._frame("S", data)
        return self._txrx_ack(frame)


class LampTriggers(threading.Thread):

    def __init__(self,
                 port: str,
                 lamp_queue: queue.Queue):
        super().__init__(daemon=True, name=f"Lamp Triggers {port}")
        self.port = port
        self.lamp_queue = lamp_queue
        self.phe: Optional[PHE3FB3] = None
        self._stop_event = threading.Event()

    def start(self):
        if self.phe is None:
            try:
                self.phe = PHE3FB3(self.port)
                self.phe.open()
            except SerialException as e:
                logger.info(f"[{self.name}] Have error connect: {e}")
                self.phe = None
        super().start()

    def run(self):
        logger.info(f"[Lamp-{self.name}] Starting")
        try:
            while not self._stop_event.is_set():
                try:
                    command, args = self.lamp_queue.get(timeout=1.0)

                    if command == "STOP":
                        break
                    result = "ERROR: Command invalid"
                    if command == "CLEAR":
                        logger.info(f"[{self.name}] Command: OFF...")
                        if self.phe is not None:
                            result = self.phe.clear_all()
                    elif command == "SET_COLOR":
                        color = args[0]
                        obj_id = args[1]
                        logger.info(f"[{self.name}] Obj {obj_id}: {color}...")
                        if self.phe is not None:
                            result = self.phe.set_single_color(color)

                    logger.info(f"[{self.name}] result: {result}")

                except queue.Empty:
                    continue
                except SerialException as e:
                    logger.info(f"[{self.name}] Communication error: {e}. Close connection...")
                    if self.phe is not None:
                        self.phe.close()
                    self.phe = None
        finally:
            if self.phe:
                self.phe.close()
            logger.info(f"[Lamp-{self.name}] End.")

    def stop(self):
        self._stop_event.is_set()
