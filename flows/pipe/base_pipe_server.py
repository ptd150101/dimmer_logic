import os
import queue
import sys
import threading
import time

import pywintypes
import win32file
import win32pipe

from app.core.constants import PIPE_TO_CLIENT_NAME, PIPE_TO_SERVER_NAME

message_queue_from_logic = queue.Queue()
_server_ready_event = threading.Event()
_shutdown_event = threading.Event()
_last_activity_time = time.time()


def _update_activity_time():
    global _last_activity_time
    _last_activity_time = time.time()


def _pipe_to_ui_thread():
    print(f"[{os.getpid()}] [PipeToUI Thread] Initializing Named pipe: {PIPE_TO_CLIENT_NAME}")
    while not _shutdown_event.is_set():
        pipe_handle = None
        try:
            pipe_handle = win32pipe.CreateNamedPipe(
                PIPE_TO_CLIENT_NAME,
                win32pipe.PIPE_ACCESS_DUPLEX,
                win32pipe.PIPE_TYPE_MESSAGE | win32pipe.PIPE_READMODE_MESSAGE | win32pipe.PIPE_WAIT,
                win32pipe.PIPE_UNLIMITED_INSTANCES,
                65536, 65536, 0, None
            )

            win32pipe.ConnectNamedPipe(pipe_handle, None)
            print(f"[{os.getpid()}] [PipeToUI Thread] UI Client connected.")

            while not _shutdown_event.is_set():
                if not message_queue_from_logic.empty():
                    msg = message_queue_from_logic.get()
                    win32file.WriteFile(pipe_handle, msg.encode("utf-8") + b'\n')
                    _update_activity_time()
                time.sleep(0.01)

        except pywintypes.error as e:
            if e.winerror == 232:
                print(f"[{os.getpid()}] [PipeToUI Thread] Broken pipe detected. UI Client has disconnected.")
            else:
                print(f"[{os.getpid()}] [PipeToUI Thread] Win32 error: {e}")
        except Exception as e:
            print(f"[{os.getpid()}] [PipeToUI Thread] General error: {e}")
        finally:
            if pipe_handle:
                win32file.CloseHandle(pipe_handle)
            print(f"[{os.getpid()}] [PipeToUI Thread] Pipe handle closed. Retrying connection...")


def _pipe_from_logic_listener_thread():
    try:
        while not _shutdown_event.is_set():
            pipe_instance_handle = None
            try:
                pipe_instance_handle = win32pipe.CreateNamedPipe(
                    PIPE_TO_SERVER_NAME,
                    win32pipe.PIPE_ACCESS_INBOUND,
                    win32pipe.PIPE_TYPE_MESSAGE | win32pipe.PIPE_READMODE_MESSAGE | win32pipe.PIPE_WAIT,
                    win32pipe.PIPE_UNLIMITED_INSTANCES,
                    65536, 65536,
                    0, None
                )
                win32pipe.ConnectNamedPipe(pipe_instance_handle, None)
                _update_activity_time()
                while not _shutdown_event.is_set():
                    result, data = win32file.ReadFile(pipe_instance_handle, 65536)
                    if not data:
                        break

                    decoded_data = data.decode('utf-8').strip()
                    if decoded_data == "__SHUTDOWN__":
                        print("[Server Manager] Shutdown command received from client.")
                        _shutdown_event.set()
                        break
                    _update_activity_time()
                    message_queue_from_logic.put(decoded_data)

            except pywintypes.error as e:
                time.sleep(0.1 if e.winerror in (231, 109) else 1)
            except Exception as e:
                print(e)
                time.sleep(1)
            finally:
                if pipe_instance_handle:
                    for fn in (win32pipe.DisconnectNamedPipe, win32file.CloseHandle):
                        try:
                            fn(pipe_instance_handle)
                        except pywintypes.error as ex:
                            if ex.winerror != 6:
                                break
    except Exception as e:
        print(f"[{os.getpid()}] [PipeFromLogic Thread] Error initializing or operating pipe from Logic: {e}")


def start_main_pipe_server_process():
    global _last_activity_time
    _last_activity_time = time.time()

    threading.Thread(target=_pipe_to_ui_thread, daemon=True).start()
    threading.Thread(target=_pipe_from_logic_listener_thread, daemon=True).start()

    # _server_ready_event.set()

    print(f"[{os.getpid()}] [Main pipe Server Process] Server started. Waiting for activity...")
    try:
        while not _shutdown_event.is_set():
            time.sleep(0.5)
    except KeyboardInterrupt:
        print("\nMain pipe Server is exiting manually...")
        _shutdown_event.set()
    except Exception as e:
        print(f"[{os.getpid()}] [Main pipe Server Process] Error in the server main thread: {e}")
        _shutdown_event.set()
    finally:
        message_queue_from_logic.put(None)
        print(f"[{os.getpid()}] [Main pipe Server Process] Server has stopped.")
        sys.exit(0)


if __name__ == '__main__':
    start_main_pipe_server_process()
