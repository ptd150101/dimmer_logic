import math

import numpy as np
from numba import njit

from app.core.constants import DEFAULT_ON_EVENT_VALUE, DEFAULT_OFF_EVENT_VALUE


@njit
def calculate_event_to_image_numba(events,
                                   width: int,
                                   height: int,
                                   pixel_value: int,
                                   on_value: int = DEFAULT_ON_EVENT_VALUE,
                                   off_value: int = DEFAULT_OFF_EVENT_VALUE):
    """
    Calculate event to image optimized with Numba.
    :param events: events
    :param width: width of image
    :param height: height of image
    :param pixel_value:pixel_value
    :param on_value: on value
    :param off_value: off value

    :return:
    """
    image = np.full((height, width), pixel_value, dtype=np.float32)
    for ev in events:
        x = ev['x']
        y = ev['y']
        p = ev['p']
        value = on_value if p == 1 else off_value
        image[y, x] += value
    return image


@njit
def compute_histogram_and_cdf(image, max_value):
    hist, _ = np.histogram(image.flatten(), max_value + 1, [0, max_value])
    cdf = hist.cumsum()

    threshold = math.floor(max_value * 0.01)
    cdf_m = np.where(cdf > threshold, cdf, 0)

    cdf_m = (cdf_m - cdf_m.min()) * max_value / (cdf_m.max() - cdf_m.min())
    return cdf_m.astype(np.uint16)
