import json
import sys
import time
from typing import Union, Any, Dict

from app.core.constants import PIPE_TO_SERVER_NAME
from app.core.message import STATUS_MESSAGES

try:
    import win32file
    import win32pipe
    import pywintypes
except ImportError:
    win32file = win32pipe = pywintypes = None


class PipeOpenError(Exception):
    pass


class NamedPipeClient:

    def __init__(
            self,
            pipe_name: str = PIPE_TO_SERVER_NAME,
            max_open_retries: int = 5,
            retry_delay_base: float = 0.5,
    ):
        self.pipe_name = pipe_name
        self.max_open_retries = max_open_retries
        self.retry_delay_base = retry_delay_base
        self._handle = None

        if sys.platform != "win32":
            raise EnvironmentError("Win32 named pipes are only supported on Windows.")

        if win32file is None or win32pipe is None:
            raise ImportError("Missing pywin32 (win32file/win32pipe). Please install it with: pip install pywin32")

    def open(self) -> None:
        for i in range(self.max_open_retries):
            try:
                handle = win32file.CreateFile(
                    self.pipe_name,
                    win32file.GENERIC_WRITE,
                    0, None,
                    win32file.OPEN_EXISTING,
                    0, None
                )
                win32pipe.SetNamedPipeHandleState(
                    handle, win32pipe.PIPE_READMODE_MESSAGE, None, None
                )
                self._handle = handle
                return
            except pywintypes.error as e:
                if e.winerror in (2, 231):
                    time.sleep(self.retry_delay_base * (2 ** i))
                else:
                    raise
            except Exception:
                raise

        raise PipeOpenError(f"Could not open pipe '{self.pipe_name}' after {self.max_open_retries} attempts.")

    def close(self) -> None:
        if self._handle is not None:
            try:
                win32file.CloseHandle(self._handle)
            except pywintypes.error as ex:
                if getattr(ex, "winerror", None) != 6:
                    pass
            finally:
                self._handle = None

    def __enter__(self):
        self.open()
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()

    def is_open(self) -> bool:
        return self._handle is not None

    def send(self,
             screen: str,
             status_code: str,
             data: Union[str, list, Dict, Any] = None,
             message: str = None) -> bool:

        if not self.is_open():
            return False

        payload = {"screen": screen, "data": data if data is not None else {}, "status_code": status_code}
        if message is None:
            payload["message"] = STATUS_MESSAGES.get(status_code, '')
        else:
            payload["message"] = message
        try:
            json_string = json.dumps(payload, ensure_ascii=False) + '\n'
            data_to_send = json_string.encode("utf-8")

            win32file.WriteFile(self._handle, data_to_send)
            return True
        except pywintypes.error as e:
            print(f"Win32 error when sending data through pipe: {e}")
            return False
        except Exception as e:
            print(f"General error when sending JSON data: {e}")
            return False
