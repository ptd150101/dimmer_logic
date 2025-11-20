import argparse
import os
import traceback
from pathlib import Path

import numpy as np

from app.core.constants import DEFAULT_HEAT_KERNEL_SIZE, DEFAULT_HEAT_MINIMAL_AREA, DEFAULT_HEAT_IMG_THRESHOLD, \
    DEFAULT_HEAT_MINIMAL_INTENSITY

from app.core.enums import Screen, StatusCode
from app.core.loggers import get_app_logger
from app.pipe.pipe_utils import get_pipe_client
from app.utils import img_utils
from app.utils.img_utils import visualize_results, init_heatmap_processor

logger = get_app_logger()
def get_args():
    parser = argparse.ArgumentParser(description="Run FastFlow inference with different modes.")

    parser.add_argument('--histogram_path',
                        type=str,
                        help="Histogram image path")
    parser.add_argument('--heatmap_path',
                        type=str,
                        help="Heatmap image path")
    parser.add_argument('--heat_kernel_size',
                        type=int,
                        default=DEFAULT_HEAT_KERNEL_SIZE,
                        help="Blur kernel size for processing heatmap")
    parser.add_argument('--heat_min_area',
                        type=int,
                        default=DEFAULT_HEAT_MINIMAL_AREA,
                        help="Heat min area for processing heatmap")
    parser.add_argument('--heat_threshold',
                        type=int,
                        default=DEFAULT_HEAT_IMG_THRESHOLD,
                        help="Heat threshold for processing heatmap")
    parser.add_argument('--heat_min_intensity',
                        type=int,
                        default=DEFAULT_HEAT_MINIMAL_INTENSITY,
                        help="Heat min intensity for processing heatmap")

    parser.add_argument('--export_heatmap_dir',
                        type=str,
                        help="Folder save heatmap")

    return parser.parse_args()


def run(pipe_client, config):
    if pipe_client:
        pipe_client.send(
            screen=Screen.SCREEN_C_3,
            status_code="D025"
        )
    if config.histogram_path is None or config.heatmap_path is None:
        raise FileExistsError("Path image histogram or heatmap invalid.")
    img_heatmap = np.load(config.heatmap_path)
    heatmap_h, heatmap_w = img_heatmap.shape[:2]
    img_histogram = img_utils.imread_unicode(config.histogram_path)
    img_histogram = img_utils.apply_img_to_window(img_histogram, (heatmap_h, heatmap_w))
    heatmap_processor = init_heatmap_processor(config)

    save_path = os.path.join(config.export_heatmap_dir, Path(config.histogram_path).name)

    result_img_heatmap, number_bounding_boxes = visualize_results(img_histogram, img_heatmap, heatmap_processor)
    logger.info(
        f"Params process: "
        f"Heat Kernel Size={config.heat_kernel_size}, "
        f"Heat Threshold={config.heat_threshold}, "
        f"Heat Min Intensity={config.heat_min_intensity}, "
        f"Heat Min Area={config.heat_min_area} ,"
        f"Number Bounding Box: {number_bounding_boxes}"
    )
    img_utils.save_image(result_img_heatmap, save_path)
    if pipe_client:
        pipe_client.send(
            screen=Screen.SCREEN_C_3,
            status_code="D026",
            data=save_path
        )
        pipe_client.send(
            screen=Screen.SCREEN_C_3,
            status_code="D027"
        )
        pipe_client.close()

if __name__ == '__main__':
    client = get_pipe_client()
    try:
        args = get_args()
        run(client, args)
    except KeyboardInterrupt:
        logger.info("\nProcess interrupted by user.")
    except Exception as ex:
        logger.info(f"\nAn error occurred: {ex}")
        traceback.print_exc()
        if client:
            client.send(
                screen=Screen.SCREEN_C_3,
                status_code=StatusCode.ERROR_EXCEPTION,
                message=str(ex)
            )
    finally:
        logger.info('\nFinished.')
