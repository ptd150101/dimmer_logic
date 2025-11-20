import sys

from app.core.constants import PIPE_TO_SERVER_NAME
from app.pipe.client import NamedPipeClient, PipeOpenError


def get_pipe_client(max_open_retries=1, retry_delay_base=0.1):
    client = None
    try:
        client = NamedPipeClient(pipe_name=PIPE_TO_SERVER_NAME, max_open_retries=max_open_retries,
                                 retry_delay_base=retry_delay_base)
        client.open()
    except PipeOpenError as e:
        print(f"[Pipe Client] Error connecting to pipe server: {e}", file=sys.stderr)
        print("[Pipe Client] Continuing without UI logging.", file=sys.stderr)
        client = None
    except Exception as e:
        print(f"[Pipe Client] Unknown error while attempting to connect: {e}", file=sys.stderr)
        client = None
    return client
