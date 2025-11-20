import time

import cupy as cp
import cv2

from app.core.loggers import get_app_logger
from app.utils import common, img_utils

logger = get_app_logger()


def crop_precut_with_projection(gpu_image: cp.ndarray,
                                obj_id: int,
                                threshold_ratio: float = 0.2,
                                padding: int = 20) -> cp.ndarray:
    if gpu_image.size == 0:
        logger.warning(f"crop_precut_with_projection (ObjID:{obj_id}): Input image is empty.")
        return gpu_image

    try:
        t_start = time.perf_counter()
        projection = cp.sum(gpu_image, axis=1, dtype=cp.float32)

        max_proj_val = cp.max(projection)
        if max_proj_val == 0:
            logger.warning(f"crop_precut_with_projection (ObjID:{obj_id}): Image is all zeros, skipping crop.")
            return gpu_image

        threshold = max_proj_val * threshold_ratio

        active_rows_indices = cp.where(projection > threshold)[0]

        if active_rows_indices.size == 0:
            logger.warning(
                f"crop_precut_with_projection (ObjID:{obj_id}): No rows found above threshold ({threshold:.2f}). Returning original image.")
            return gpu_image


        y_start = int(cp.min(active_rows_indices))
        y_end = int(cp.max(active_rows_indices))


        h, w = gpu_image.shape
        y_start_padded = max(0, y_start - padding)
        y_end_padded = min(h, y_end + 1 + padding)

        cropped_image = gpu_image[y_start_padded:y_end_padded, :]

        t_end = time.perf_counter()
        logger.info(
            f"###NORMAL_HIS_PERF### ObjID:{obj_id} Step 0 (Pre-Cut) from {gpu_image.shape} to {cropped_image.shape} took: {(t_end - t_start) * 1000:.2f} ms")

        return cropped_image

    except Exception as e:
        logger.error(f"Error in crop_precut_with_projection (ObjID:{obj_id}): {e}", exc_info=True)
        return gpu_image


img_paths = []
img_dir = r"C:\Users\doandv\Desktop\DIM\3010\Data"
save_dir = r"C:\Users\doandv\Desktop\DIM\3010\Crop"
common.files_from_directory(img_paths, img_dir, '.png')
i = 0
for img_path in img_paths:
    img = cv2.imread(img_path, cv2.IMREAD_UNCHANGED)
    img_gpu = cp.asarray(img)
    cropped_image_gpu = crop_precut_with_projection(img_gpu, obj_id=i)
    crop_img_cpu = cp.asnumpy(cropped_image_gpu)
    save_path = img_path.replace(img_dir, save_dir)
    img_utils.save_image(crop_img_cpu, save_path)
    i += 1
