import numpy as np
from numba import cuda

from app.core.constants import DEFAULT_ON_EVENT_VALUE, DEFAULT_OFF_EVENT_VALUE


@cuda.jit
def calculate_event_to_image_cuda(events, image, on_value, off_value):
    idx = cuda.grid(1)

    if idx >= len(events):
        return

    ev = events[idx]
    x = int(ev['x'])
    y = int(ev['y'])
    p = int(ev['p'])
    value = on_value if p == 1 else off_value
    cuda.atomic.add(image, (y, x), value)


@cuda.jit
def subtract_scalar_kernel(array, scalar):
    idx = cuda.grid(1)
    if idx < array.size:
        rows, cols = array.shape
        row, col = divmod(idx, cols)
        array[row, col] -= scalar


def run_frame_cuda(events,
                   image_size,
                   pixel_value,
                   on_value=DEFAULT_ON_EVENT_VALUE,
                   off_value=DEFAULT_OFF_EVENT_VALUE):
    max_y = np.max(events['y'])
    height, width = image_size
    if max_y > height:
        height = int(max_y) + 1
    image = np.full((height, width), pixel_value, dtype=np.float32)

    events_device = cuda.to_device(events)
    image_device = cuda.to_device(image)

    threads_per_block = 512
    blocks_per_grid = (len(events) + (threads_per_block - 1)) // threads_per_block

    blocks_per_grid = max(256, min(blocks_per_grid, 1024))

    calculate_event_to_image_cuda[blocks_per_grid, threads_per_block](events_device, image_device,
                                                                      on_value, off_value)

    total_pixels = image.size
    blocks_per_grid_image = (total_pixels + threads_per_block - 1) // threads_per_block

    subtract_scalar_kernel[blocks_per_grid_image, threads_per_block](
        image_device, np.float32(pixel_value)
    )

    image = image_device.copy_to_host()

    return image


def run_cuda(events,
             width,
             height,
             pixel_value,
             on_value=DEFAULT_ON_EVENT_VALUE,
             off_value=DEFAULT_OFF_EVENT_VALUE):
    image = np.full((height, width), pixel_value, dtype=np.float32)

    events_device = cuda.to_device(events)
    image_device = cuda.to_device(image)

    threads_per_block = 512
    blocks_per_grid = (len(events) + (threads_per_block - 1)) // threads_per_block

    blocks_per_grid = max(256, min(blocks_per_grid, 1024))

    calculate_event_to_image_cuda[blocks_per_grid, threads_per_block](events_device, image_device,
                                                                      on_value, off_value)

    image = image_device.copy_to_host()

    return image
