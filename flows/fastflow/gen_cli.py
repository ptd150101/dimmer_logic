import argparse
import gc
import os
import time
import traceback
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from tqdm import tqdm

from app.ai.datasets.tile_dataset import TilePatchDataset
from app.ai.pipelines.fastflow_trainers import FastFlowTrainer
from app.ai.pipelines.utils.dynamic_batching import run_gen_patch_cpu_optimized
from app.core.constants import DEFAULT_INPUT_SIZE, DEFAULT_BACKBONE, DEFAULT_OVERLAP, DEFAULT_HEAT_KERNEL_SIZE, \
    DEFAULT_HEAT_MINIMAL_AREA, DEFAULT_HEAT_IMG_THRESHOLD, DEFAULT_HEAT_MINIMAL_INTENSITY, INT16_MAX_VALUE
from app.core.enums import LearnMethod, CombineMethod, Screen, StatusCode
from app.core.loggers import get_app_logger
from app.pipe.pipe_utils import get_pipe_client
from app.utils import img_utils, patch_utils
from app.utils.img_utils import visualize_results, init_heatmap_processor

logger = get_app_logger()
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def get_args():
    """Parses command-line arguments for the inference script."""
    parser = argparse.ArgumentParser(description="Run FastFlow inference with different modes.")
    parser.add_argument('--learn_method',
                        type=int,
                        required=True,
                        default=LearnMethod.PATCH,
                        choices=[LearnMethod.PATCH, LearnMethod.PARALLEL],
                        help="Mode to run: '0: patch' for a single model, '1:parallel' for two models.")
    parser.add_argument('--data_root',
                        type=str,
                        required=True,
                        help="Path to the directory containing images to process.")

    parser.add_argument('--save_dir',
                        type=str,
                        required=True,
                        help="Path to the directory to save results.")

    parser.add_argument('--overlap',
                        type=float,
                        default=DEFAULT_OVERLAP,
                        help="Overlap ratio between patches.")

    # Arguments for model 1 (required for both modes)
    parser.add_argument('--m1_patch_size',
                        type=int,
                        required=True,
                        help="Patch size for model 1.")
    parser.add_argument('--m1_input_size',
                        type=int,
                        default=DEFAULT_INPUT_SIZE,
                        help="Input size for model 1.")
    parser.add_argument('--backbone',
                        type=str,
                        default=DEFAULT_BACKBONE,
                        help="Backbone name for model.")
    parser.add_argument('--m1_weight_path',
                        type=str,
                        required=True,
                        help="Path to the weight file for model 1.")

    # Arguments for model 2 (only for 'parallel' mode)
    parser.add_argument('--m2_patch_size',
                        type=int,
                        help="Patch size for model 2 (for 'parallel' mode).")
    parser.add_argument('--m2_input_size',
                        type=int,
                        default=DEFAULT_INPUT_SIZE,
                        help="Input size for model 2.")
    parser.add_argument('--m2_weight_path',
                        type=str,
                        help="Path to the weight file for model 2 (for 'parallel' mode).")

    ## arguments for process heatmap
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

    # Argument for combining maps (only for 'parallel' mode)
    parser.add_argument('--combine_method',
                        type=str,
                        default=CombineMethod.MEAN,
                        choices=[CombineMethod.MEAN, CombineMethod.MAX, CombineMethod.SUM, CombineMethod.MIN],
                        help="Method for combining anomaly maps (in 'parallel' mode).")

    parser.add_argument('--export_dir_tmp',
                        type=str,
                        help="Dir export image heatmap tmp")

    return parser.parse_args()


def load_config_model(weight_path: str):
    """Loads a FastFlow model based on a configuration."""

    model, global_size = FastFlowTrainer.load_model_weight(weight_path)
    model = model.to(device)
    model.eval()
    return model, global_size


def run_inference_on_patches(model, img_16bit, patch_size, input_size=DEFAULT_INPUT_SIZE, overlap=DEFAULT_OVERLAP):
    """Runs inference on the patches of a single image."""
    img = np.stack([img_16bit] * 3, axis=-1)
    img = img.astype(np.float32) / INT16_MAX_VALUE

    img_tensor = torch.from_numpy(img).permute(2, 0, 1).unsqueeze(0).to(device)
    patches = patch_utils.extract_patches_torch(img_tensor, patch_size, overlap)

    b, num_patches, patch_dim = patches.shape
    c_in = patch_dim // (patch_size * patch_size)
    processed_patch_maps = []
    inference_batch_size = 10

    with torch.no_grad():
        for j in tqdm(range(0, num_patches, inference_batch_size), desc=f"Infer P-Size {patch_size}", leave=False):
            end_idx = min(j + inference_batch_size, num_patches)
            batch_patches = patches[:, j:end_idx]
            batch_patches = batch_patches.reshape(-1, c_in, patch_size, patch_size)
            if patch_size != input_size:
                batch_patches = F.interpolate(
                    batch_patches,
                    size=(input_size, input_size),
                    mode='bilinear',
                    align_corners=False
                )

            batch_output = model(batch_patches)

            if batch_output.shape[-1] != patch_size:
                batch_output = F.interpolate(
                    batch_output,
                    size=(patch_size, patch_size),
                    mode='bilinear',
                    align_corners=False
                )
            batch_output = batch_output.reshape(b, end_idx - j, -1)
            processed_patch_maps.append(batch_output.cpu())
    all_processed = torch.cat(processed_patch_maps, dim=1)
    return patch_utils.reconstruct_patches_torch(all_processed, img_16bit.shape, patch_size, overlap)

def combine_anomaly_maps(map1, map2, method='min'):
    """Merges two anomaly maps using a specified method."""
    norm_map1 = map1
    norm_map2 = map2

    if method == 'mean': return (norm_map1 + norm_map2) / 2
    if method == 'max': return np.maximum(norm_map1, norm_map2)
    if method == 'min': return np.minimum(norm_map1, norm_map2)
    if method == 'sum': return norm_map1 + norm_map2
    raise ValueError(f"Invalid combination method: {method}")

def cleanup_gpu_memory():
    """Clean up GPU memory to prevent OOM."""
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()


def run(pipe_client, config):
    """Main execution function that handles both 'patch' and 'parallel' modes."""
    if pipe_client:
        pipe_client.send(
            screen=Screen.SCREEN_C_3,
            status_code="D016"
        )
    test_dataset = TilePatchDataset(data_dir=config.data_root, train=False)
    image_paths = test_dataset.image_paths
    labels = test_dataset.labels
    filter_labels = [1, 2]
    # common.files_from_directory(image_paths, config.data_root, '.png')
    if not image_paths:
        logger.warning(f"No images found in the directory: {config.data_root}")
        return

    logger.info(f"Starting processing for {len(image_paths)} images in '{config.learn_method}' mode.")

    mode = config.learn_method
    overlap = config.overlap

    # Model 1 arguments
    m1_input_size = config.m1_input_size
    m1_weight_path = config.m1_weight_path
    m1_patch_size = config.m1_patch_size
    model1, global_size_1 = load_config_model(m1_weight_path)

    heatmap_processor = init_heatmap_processor(config)

    # --- SINGLE MODEL MODE ---
    if mode == LearnMethod.PATCH:

        for (img_path, label) in tqdm(zip(image_paths, labels), desc="Processing Images"):
            if label not in filter_labels:
                continue
            s_time = time.time()
            img_16bit = img_utils.imread_unicode(img_path)
            if global_size_1 is not None:
                global_h, global_w = global_size_1
                img_16bit = img_utils.apply_img_to_window(img_16bit, (global_h, global_w))
            anomaly_map = run_gen_patch_cpu_optimized(model1,
                                                      img_16bit,
                                                      m1_input_size,
                                                      m1_patch_size,
                                                      overlap)
            viz_img, _ = visualize_results(img_16bit, anomaly_map, heatmap_processor)
            save_path = os.path.join(config.save_dir, Path(img_path).name)
            save_tmp_path = os.path.join(config.export_dir_tmp, Path(img_path).stem + '.npy')

            np.save(save_tmp_path, anomaly_map)
            img_utils.save_image(viz_img, save_path)
            e_time = time.time()
            logger.info(f"Process Time:{(e_time - s_time) * 1000} ms")
            if pipe_client:
                pipe_client.send(
                    screen=Screen.SCREEN_C_3,
                    status_code="D017",
                    data=save_path
                )

    # --- PARALLEL MODEL MODE ---
    elif mode == LearnMethod.PARALLEL:

        required_args = [config.m2_patch_size, config.m2_input_size, config.backbone, config.m2_weight_path]
        if not all(required_args):
            raise ValueError(
                "'parallel' mode requires: --m2_patch_size, --m2_input_size, --backbone, and --m2_weight_path."
            )

        m2_input_size = config.m2_input_size
        m2_weight_path = config.m2_weight_path
        m2_patch_size = config.m2_patch_size
        combine_method = config.combine_method

        model2, _ = load_config_model(m2_weight_path)

        for (img_path, label) in tqdm(zip(image_paths, labels), desc="Processing Images"):
            if label not in filter_labels:
                continue
            img_16bit = img_utils.imread_unicode(img_path)
            if global_size_1 is not None:
                global_h, global_w = global_size_1
                img_16bit = img_utils.apply_img_to_window(img_16bit, (global_h, global_w))
            s_time = time.time()
            map1 = run_gen_patch_cpu_optimized(model1, img_16bit, m1_input_size, m1_patch_size, overlap)
            map2 = run_gen_patch_cpu_optimized(model2, img_16bit, m2_input_size, m2_patch_size, overlap)
            combined_map = combine_anomaly_maps(map1, map2, combine_method)
            viz_comb, _ = visualize_results(img_16bit, combined_map, heatmap_processor)
            e_time = time.time()
            logger.info(f"Process Time:{(e_time - s_time) * 1000} ms")
            save_path = os.path.join(config.save_dir, Path(img_path).name)
            save_tmp_path = os.path.join(config.export_dir_tmp, Path(img_path).stem + '.npy')

            np.save(save_tmp_path, combined_map)
            img_utils.save_image(viz_comb, save_path)
            if pipe_client:
                pipe_client.send(
                    screen=Screen.SCREEN_C_3,
                    status_code="D017",
                    data=save_path
                )

    else:
        raise ValueError("Mode must be either 'patch' or 'parallel'.")
    cleanup_gpu_memory()
    if pipe_client:
        pipe_client.send(
            screen=Screen.SCREEN_C_3,
            status_code="D018"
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
