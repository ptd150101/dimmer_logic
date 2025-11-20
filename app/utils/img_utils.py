import datetime
import math
import os
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np
import torch

from app.acceleration import gpu_kernels, cpu_kernels
from app.ai.pipelines.heatmap_processor import GPUHeatMapProcessor
from app.core.constants import DEFAULT_ON_EVENT_VALUE, DEFAULT_OFF_EVENT_VALUE, DEFAULT_GLOBAL_MIN, DEFAULT_GLOBAL_MAX, \
    INT16_MAX_VALUE, INT8_MAX_VALUE
from app.core.datatypes import BoundingBox, HeatMapConfig
from app.core.enums import CombineMethod
from app.utils import common

if torch.cuda.is_available():
    import cupy as cp
    from cupyx.scipy.ndimage import zoom


#############################
# Blur image
###############################

def gaussian_blur(image: np.ndarray, kernel_size: int):
    return cv2.GaussianBlur(image, (kernel_size, kernel_size), 0)


def median_blur(gray_image: np.ndarray, kernel_size: int):
    return cv2.medianBlur(gray_image, kernel_size)


def average_blur(gray_image: np.ndarray, kernel_size: int):
    return cv2.blur(gray_image, (kernel_size, kernel_size))


#### Binary threshold image
def get_binary_image_threshold(image: np.ndarray, threshold: int):
    """
    Get binary image with threshold
    :param image: Image to get binary
    :param threshold: Threshold value
    :return:
    """
    threshold, gray_img = cv2.threshold(image, threshold, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return gray_img


###### Read and write image

def read_gray_image(img_path, flag=False):
    if not common.is_file_exists(img_path):
        raise FileNotFoundError(f"File {img_path} not found")

    with open(img_path, 'rb') as f:
        image_bytes = f.read()
    nparr = np.frombuffer(image_bytes, np.uint8)
    if not flag:
        gray_img = cv2.imdecode(nparr, cv2.IMREAD_GRAYSCALE)
    else:
        gray_img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    return gray_img


def imread_unicode(path, flags=cv2.IMREAD_UNCHANGED):
    try:
        data = np.fromfile(path, dtype=np.uint8)
        return cv2.imdecode(data, flags)
    except Exception as e:
        print(f"Lỗi đọc ảnh {path}: {e}")
        return None


def save_image(image: np.ndarray, save_path: str):
    save_dir = Path(save_path).parent.absolute()
    os.makedirs(save_dir, exist_ok=True)
    file_extension = Path(save_path).suffix
    is_success, encoded_image = cv2.imencode(file_extension, image)
    if is_success:
        encoded_image.tofile(save_path)
    else:
        print(f"Failed to encode image for saving to: {save_path}")


##### Event to image
def calculate_center_value(on_value, off_value):
    if on_value * off_value >= 0:
        pixel_value = 0
    else:
        value_center = int((abs(on_value) + abs(off_value)) / 2)
        if on_value > off_value:
            pixel_value = on_value - value_center
        else:
            pixel_value = off_value - value_center
    return pixel_value


def calculate_event_to_image(events,
                             width: int,
                             height: int,
                             on_value: int = DEFAULT_ON_EVENT_VALUE,
                             off_value: int = DEFAULT_OFF_EVENT_VALUE):
    pixel_value = calculate_center_value(on_value, off_value)
    if torch.cuda.is_available():
        return gpu_kernels.run_cuda(events, width, height, pixel_value, on_value, off_value)
    else:
        return cpu_kernels.calculate_event_to_image_numba(events, width, height, pixel_value, on_value, off_value)


###### Image utils

def get_name_with_time():
    now = datetime.datetime.now()
    timestamp = now.strftime("%Y%m%d-%H%M%S")
    return timestamp


def draw_bounding_boxes(image: np.ndarray, bounding_boxes: List[BoundingBox], box_color=(255, 0, 0)):
    for box in bounding_boxes:
        start_point = (box.x_min, box.y_min)
        end_point = (box.x_max, box.y_max)
        cv2.rectangle(image, start_point, end_point, box_color, 2)


def draw_text_in_image(image, text, text_color=(255, 255, 255), font_scale=1, copy=True):
    if copy:
        copy_img = image.copy()
    else:
        copy_img = image
    if len(copy_img.shape) == 2:
        copy_img = cv2.cvtColor(copy_img, cv2.COLOR_GRAY2BGR)
    cv2.putText(copy_img, text, (50, 50), cv2.FONT_HERSHEY_SIMPLEX, font_scale, text_color, 2)
    return copy_img


def put_line(hist8bit_rgb, start, end, color=(0, 0, 255)):
    h, w = hist8bit_rgb.shape[:2]
    offset_start = start % h
    offset_end = end % h
    cv2.line(hist8bit_rgb, (0, int(offset_start)), (1280, int(offset_start)), color, 3)
    cv2.line(hist8bit_rgb, (0, int(offset_end)), (1280, int(offset_end)), color, 3)


def apply_img_to_window(img, window_size):
    img_h, img_w = img.shape
    window_h, window_w = window_size
    zero_img = np.zeros(shape=window_size, dtype=np.uint16)
    if img_h >= window_h or img_w >= window_w:
        min_scale = min(window_h / img_h, window_w / img_w)
        s_h = int(min_scale * img_h)
        s_w = int(min_scale * img_w)
        resized = cv2.resize(img, (s_w, s_h), interpolation=cv2.INTER_AREA)
        y_offset = (window_h - s_h) // 2
        x_offset = (window_w - s_w) // 2
        zero_img[y_offset:y_offset + s_h, x_offset:x_offset + s_w] = resized
    else:
        h_start = window_h // 2 - img_h // 2 - 1
        w_start = window_w // 2 - img_w // 2 - 1
        h_end = h_start + img_h
        w_end = w_start + img_w
        zero_img[h_start:h_end, w_start:w_end] = img
    return zero_img


def apply_img_to_window_gpu(img, window_size):
    """
    Apply image to window using GPU-only operations with CuPy

    Args:
        img: Input CuPy array (cp.ndarray)
        window_size: Target window size (height, width)

    Returns:
        Image fitted to window (cp.ndarray)
    """
    img_h, img_w = img.shape
    window_h, window_w = window_size

    # Create zero image on GPU
    zero_img = cp.zeros(shape=window_size, dtype=cp.uint16)

    if img_h >= window_h or img_w >= window_w:
        # Need to resize using GPU
        min_scale = min(window_h / img_h, window_w / img_w)

        # Use CuPy zoom for GPU resize
        resized = zoom(img, min_scale, order=1, prefilter=False)  # order=1 for bilinear
        s_h, s_w = resized.shape

        # Center the resized image
        y_offset = (window_h - s_h) // 2
        x_offset = (window_w - s_w) // 2
        zero_img[y_offset:y_offset + s_h, x_offset:x_offset + s_w] = resized
    else:
        # Image fits in window - center it
        h_start = window_h // 2 - img_h // 2 - 1
        w_start = window_w // 2 - img_w // 2 - 1
        h_end = h_start + img_h
        w_end = w_start + img_w
        zero_img[h_start:h_end, w_start:w_end] = img

    return zero_img


def normalize_anomaly_map_global(anomaly_map,
                                 global_min: float = DEFAULT_GLOBAL_MIN,
                                 global_max: float = DEFAULT_GLOBAL_MAX):
    anomaly_map = np.where(anomaly_map < global_min, global_min, anomaly_map)
    anomaly_map = np.where(anomaly_map > global_max, global_max, anomaly_map)
    norm_map = (anomaly_map - global_min) / (global_max - global_min)
    norm_map = (norm_map * 255).clip(0, 255)
    norm_map = norm_map.astype(np.uint8)
    return norm_map


def normalize_anomaly_map_global_gpu(anomaly_map: cp.ndarray,
                                     global_min: float = DEFAULT_GLOBAL_MIN,
                                     global_max: float = DEFAULT_GLOBAL_MAX) -> cp.ndarray:
    clipped_map = cp.clip(anomaly_map, global_min, global_max)

    if global_max > global_min:
        norm_map = (clipped_map - global_min) / (global_max - global_min)
    else:
        norm_map = cp.zeros_like(clipped_map)

    norm_map = (norm_map * 255).clip(0, 255)
    norm_map = norm_map.astype(cp.uint8)

    return norm_map


def convert_range(values, old_min, old_max, new_min, new_max):
    return ((values - old_min) / (old_max - old_min)) * (new_max - new_min) + new_min


def filter_his_zero_value(xp, image, his_zero: int):
    """
    Optimized: Normalize image without unnecessary copies
    """
    min_val = xp.min(image)
    max_val = xp.max(image)
    fill_zero_value = min_val - his_zero

    normalized = xp.where(image == 0, fill_zero_value, image)

    if max_val > fill_zero_value:
        result = ((normalized - fill_zero_value) / (max_val - fill_zero_value)) * INT16_MAX_VALUE
    else:
        result = xp.zeros_like(normalized, dtype=xp.uint16)

    return result.astype(xp.uint16)


####################################
# Histogram Equalization
######################################


def compute_cdf(cdf, max_value):
    """
    Optimized: Compute CDF with reduced memory operations
    """
    threshold = math.floor(max_value * 0.01)

    mask = cdf > threshold
    if not cp.any(mask):
        return cp.zeros_like(cdf, dtype=cp.uint16)

    cdf_min = cp.min(cdf[mask])
    cdf_max = cp.max(cdf)

    if cdf_max > cdf_min:
        cdf_normalized = ((cdf - cdf_min) * max_value) / (cdf_max - cdf_min)
        cdf_normalized = cp.where(mask, cdf_normalized, 0)
    else:
        cdf_normalized = cp.zeros_like(cdf)

    return cdf_normalized.astype(cp.uint16)


def histogram_equalization_image_gpu(image, return_cpu: bool = True):
    """
    Optimized: Histogram equalization using CuPy with bincount
    """
    if isinstance(image, np.ndarray):
        image = cp.asarray(image)

    img_max = cp.max(image)

    if img_max > INT16_MAX_VALUE:
        img_scale = ((image / img_max) * INT16_MAX_VALUE).astype(cp.uint16)
    elif img_max == 0:
        result = cp.zeros_like(image, dtype=cp.uint16)
        return result.get() if return_cpu else result
    else:
        img_scale = image.astype(cp.uint16)

    # Use bincount instead of histogram for better performance
    img_flat = img_scale.ravel()
    img_flat = cp.clip(img_flat, 0, INT16_MAX_VALUE)
    hist = cp.bincount(img_flat, minlength=INT16_MAX_VALUE + 1)

    # Compute CDF
    cdf = hist.cumsum()
    cdf_normalized = compute_cdf(cdf, INT16_MAX_VALUE)

    # Apply equalization
    result = cdf_normalized[img_scale]

    # Cleanup
    del hist, cdf, cdf_normalized, img_scale, img_flat
    cp.get_default_memory_pool().free_all_blocks()

    return result.get() if return_cpu else result


def histogram_equalization_image_cpu(image):
    """
    Histogram equalization image using NumPy and Numba for optimization.
    :param image: Input image as a NumPy array
    :return: Equalized image
    """
    gamma_max = np.max(image)

    if gamma_max > INT16_MAX_VALUE:
        scaled_arr = (image / gamma_max) * INT16_MAX_VALUE
        img_scale = scaled_arr.astype(np.uint16)
    else:
        img_scale = image.astype(np.uint16)

    cdf_m2 = cpu_kernels.compute_histogram_and_cdf(img_scale, INT16_MAX_VALUE)

    hist_mask = cdf_m2[img_scale]
    return hist_mask


def histogram_equalization_image(image, return_cpu: bool = False):
    if torch.cuda.is_available():
        return histogram_equalization_image_gpu(image, return_cpu=return_cpu)
    else:
        return histogram_equalization_image_cpu(image)


def normalize_image_by_cp_and_np(xp, image, bits=INT8_MAX_VALUE):
    """
    Normalize image
    """
    max_value = xp.max(image)

    if max_value > 0:
        scaled_arr = (image / max_value) * bits
    else:
        scaled_arr = image
    if bits == INT8_MAX_VALUE:
        return scaled_arr.astype(xp.uint8)
    else:
        return scaled_arr.astype(xp.uint16)


def combine_anomaly_map(m1_map, m2_map, method=CombineMethod.MEAN):
    normal_m1 = m1_map
    normal_m2 = m2_map
    if method == 'sum':
        combine = normal_m1 + normal_m2
    elif method == 'mean':
        combine = (normal_m1 + normal_m2) / 2
    elif method == 'max':
        combine = np.maximum(normal_m1, normal_m2)
    elif method == 'min':
        combine = np.minimum(normal_m1, normal_m2)
    else:
        raise ValueError("Phương thức phải là 'sum', 'mean', 'max' hoặc 'min'")
    return combine


def combine_anomaly_map_gpu(m1_map: cp.ndarray,
                            m2_map: cp.ndarray,
                            method=CombineMethod.MEAN) -> cp.ndarray:
    if method == 'sum':
        return m1_map + m2_map
    elif method == 'mean':
        return (m1_map + m2_map) / 2
    elif method == 'max':
        return cp.maximum(m1_map, m2_map)
    elif method == 'min':
        return cp.minimum(m1_map, m2_map)
    else:
        raise ValueError("Phương thức phải là 'sum', 'mean', 'max' hoặc 'min'")


def resize_image_window_size(image, window_size: Tuple[int, int]):
    """
    Resize image to window size
    :param image: Image
    :param window_size: Window size
    :return:
    """
    height, width = image.shape[:2]
    window_width, window_height = window_size
    ratio_height = window_height / height
    ratio_width = window_width / width
    if ratio_height < ratio_width:
        ratio = ratio_height
    else:
        ratio = ratio_width
    resize_window = (int(width * ratio), int(height * ratio))
    return cv2.resize(image, resize_window)


def resize_image_histogram(img_16bit, h, w, max_size=200):
    scale = max_size / max(h, w)
    new_w, new_h = int(w * scale), int(h * scale)
    thumbnail_img = cv2.resize(img_16bit, (new_w, new_h), interpolation=cv2.INTER_AREA)
    return thumbnail_img


def calculate_required_thickness(original_width, original_height,
                                 target_width=1280, target_height=740,
                                 desired_final_thickness=2):
    scale_factor = min(target_width / original_width, target_height / original_height)

    required_thickness = math.ceil(desired_final_thickness / scale_factor)

    return int(required_thickness)

def init_heatmap_processor(config):
    heat_config = HeatMapConfig(
        kernel_size=config.heat_kernel_size,
        mask_threshold=config.heat_threshold,
        min_area=config.heat_min_area,
        min_intensity=config.heat_min_intensity,
    )
    heat_processor = GPUHeatMapProcessor(heat_config)
    return heat_processor

def visualize_results(image, anomaly_map, heatmap_processor: GPUHeatMapProcessor):
    """Visualizes the anomaly map and overlays it on the original image."""
    normal_map = normalize_anomaly_map_global(anomaly_map)
    label, bounding_boxes = heatmap_processor.process_and_evaluate_image(normal_map)
    heatmap = cv2.applyColorMap(normal_map, cv2.COLORMAP_JET)
    img_8bit = (image / 256.0).astype(np.uint8)
    img_bgr = cv2.cvtColor(img_8bit, cv2.COLOR_GRAY2BGR)

    overlay = cv2.addWeighted(img_bgr, 0.8, heatmap, 0.2, 0)
    draw_bounding_boxes(overlay, bounding_boxes)

    final_image = np.copy(img_bgr)
    draw_bounding_boxes(final_image, bounding_boxes, box_color=(0, 0, 255))
    label_text = "NG" if label else "OK"
    label_color = (0, 0, 255) if label else (0, 255, 0)
    cv2.putText(final_image, label_text, (60, 60), cv2.FONT_HERSHEY_SIMPLEX, 2, label_color, 5)

    return cv2.hconcat([img_bgr, heatmap, overlay, final_image]), len(bounding_boxes)
