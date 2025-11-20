import time
from typing import Union, Tuple, List

import cupy as cp
import cupyx.scipy.ndimage as cndi
import numpy as np

from app.config import app_config
from app.core.datatypes import OptiGpuSegmentConfig
from app.core.loggers import get_app_logger

logger = get_app_logger()

# Define constants for CUDA kernel tiling, matching the #define values in the kernel source
TILE_W = 32
TILE_H = 8

# Define INT16_MAX_VALUE if it's a common constant
INT16_MAX_VALUE = np.iinfo(np.int16).max

class OneShotKernelProcessor:
    """
    This class encapsulates a fused CUDA kernel that performs the first part of the 
    pre-processing chain (Normalize, Gaussian, Threshold) in one go.
    """

    def __init__(self, config: OptiGpuSegmentConfig):
        self.config = config
        self.preprocess_kernel = self._compile_kernels()

    def _compile_kernels(self):
        """
        Defines and compiles the custom CUDA kernels using CuPy's RawKernel.
        """
        cuda_source = r'''
        #include <cuda_runtime.h>
        #include <cupy/carray.cuh>

        // --- Kernel configuration --- 
        #define TILE_W 32
        #define TILE_H 8
        #define KERNEL_RADIUS 2 // For a 5x5 kernel
        #define SHARED_MEM_W (TILE_W + 2 * KERNEL_RADIUS)
        #define SHARED_MEM_H (TILE_H + 2 * KERNEL_RADIUS)

        // --- Main Fused Pre-processing Kernel ---
        extern "C" __global__
        void preprocess_fused_kernel(
            const unsigned short* input, 
            bool* output_mask,
            int H, int W,
            unsigned int min_val, unsigned int max_val,
            float threshold_value, int kernel_size
        ) {
            __shared__ float s_float_tile[SHARED_MEM_H][SHARED_MEM_W];

            int tx = threadIdx.x;
            int ty = threadIdx.y;
            int gx = blockIdx.x * TILE_W + tx;
            int gy = blockIdx.y * TILE_H + ty;

            // --- Step 1: Load, NORMALIZE, then store in Shared Memory ---
            int thread_id_in_block = ty * TILE_W + tx;
            int shared_mem_size = SHARED_MEM_W * SHARED_MEM_H;
            float range = (float)max_val - (float)min_val;

            for (int i = thread_id_in_block; i < shared_mem_size; i += (TILE_W * TILE_H)) {
                int x = i % SHARED_MEM_W;
                int y = i / SHARED_MEM_W;
                int load_x = blockIdx.x * TILE_W + x - KERNEL_RADIUS;
                int load_y = blockIdx.y * TILE_H + y - KERNEL_RADIUS;

                float pixel_val = 0.0f;
                if (load_x >= 0 && load_x < W && load_y >= 0 && load_y < H) {
                    pixel_val = (float)input[load_y * W + load_x];
                }
                s_float_tile[y][x] = (range > 0) ? (pixel_val - min_val) * (255.0f / range) : 0.0f;
            }
            __syncthreads();

            if (gx >= W || gy >= H) return;

            int shared_x = tx + KERNEL_RADIUS;
            int shared_y = ty + KERNEL_RADIUS;

            // --- Step 2: Filter NORMALIZED data ---
            float blurred_val = 0.0f;
            float inv_kernel_area = 1.0f / (float)(kernel_size * kernel_size);
            for (int r = -KERNEL_RADIUS; r <= KERNEL_RADIUS; r++) {
                for (int c = -KERNEL_RADIUS; c <= KERNEL_RADIUS; c++) {
                    blurred_val += s_float_tile[shared_y + r][shared_x + c];
                }
            }
            blurred_val *= inv_kernel_area;

            // --- Step 3: Threshold and Write Final Result ---
            output_mask[gy * W + gx] = blurred_val > threshold_value;
        }
        '''
        logger.info("Compiling Hybrid Fused CUDA Kernel (Normalize, Filter, Threshold)...")
        preprocess_kernel = cp.RawKernel(cuda_source, "preprocess_fused_kernel", options=('-D_FORCE_INLINES',))
        logger.info("CUDA Kernel compiled successfully.")
        return preprocess_kernel

    def execute(self, image_16bit: cp.ndarray, timings: List[Tuple[str, float]]) -> cp.ndarray:
        """
        Executes the fused kernel and returns the thresholded binary mask.
        """
        t_start = time.perf_counter()
        H, W = image_16bit.shape

        percentile_vals = cp.percentile(image_16bit, [1, 99])
        min_val = percentile_vals[0].item()
        max_val = percentile_vals[1].item()

        timings.append(("Robust Percentile Reduction", (time.perf_counter() - t_start) * 1000))
        t_step1 = time.perf_counter()

        # Allocate buffer for the final output mask
        binary_mask = cp.empty((H, W), dtype=cp.bool_)

        block_dim = (TILE_W, TILE_H, 1)
        grid_dim = ((W + TILE_W - 1) // TILE_W, (H + TILE_H - 1) // TILE_H, 1)

        self.preprocess_kernel(
            grid_dim, block_dim,
            (image_16bit, 
             binary_mask, 
             H, W,
             int(min_val), int(max_val),
             cp.float32(self.config.threshold_value),
             cp.int32(self.config.kernel_size))
        )
        timings.append(("Fused Kernel (Norm/Filt/Thresh)", (time.perf_counter() - t_step1) * 1000))

        return binary_mask


class OptimizerSegmentHistogramGPU:

    def __init__(self, config: OptiGpuSegmentConfig):
        self.config = config
        self.threshold_value = config.threshold_value
        self.padding = config.padding
        self.kernel_size = config.kernel_size
        self.kernel_processor = OneShotKernelProcessor(config)

    def cut_object_precise_gpu(self,
                               gray_cp: cp.ndarray,
                               timings: List[Tuple[str, float]]):

        # Step 1: Get thresholded mask from our fused kernel
        binary = self.kernel_processor.execute(gray_cp, timings)

        # Step 2: Apply morphology using CuPy's optimized functions in the correct order
        t_morph_start = time.perf_counter()
        kernel_structure = cp.ones((self.kernel_size, self.kernel_size), dtype=cp.bool_)
        
        # Opening first to remove small noise
        binary = cndi.binary_opening(binary, structure=kernel_structure, iterations=1)
        # Closing after to fill holes in the main object
        binary = cndi.binary_closing(binary, structure=kernel_structure)
        binary = cndi.binary_closing(binary, structure=kernel_structure)
        timings.append(("CuPy Morphology (Opening/Closing)", (time.perf_counter() - t_morph_start) * 1000))

        t_step6 = time.perf_counter()

        labels, num = cndi.label(binary)
        timings.append(("Labeling", (time.perf_counter() - t_step6) * 1000))
        t_step7 = time.perf_counter()

        if int(num) == 0:
            return [0, 0, 0, 0]

        cnt = cp.bincount(labels.ravel())
        timings.append(("Bincount", (time.perf_counter() - t_step7) * 1000))
        t_step8 = time.perf_counter()

        cnt[0] = 0
        largest = cp.argmax(cnt)
        sel = (labels == largest)
        timings.append(("Find Largest", (time.perf_counter() - t_step8) * 1000))
        t_step9 = time.perf_counter()

        ys, xs = cp.where(sel)
        timings.append(("Where", (time.perf_counter() - t_step9) * 1000))
        t_step10 = time.perf_counter()

        if ys.size == 0:
            return [0, 0, 0, 0]

        y1_gpu, y2_gpu = cp.min(ys), cp.max(ys)
        x1_gpu, x2_gpu = cp.min(xs), cp.max(xs)
        coords_gpu = cp.array([y1_gpu, y2_gpu, x1_gpu, x2_gpu])
        timings.append(("Min/Max Coords", (time.perf_counter() - t_step10) * 1000))
        t_step11 = time.perf_counter()

        coords_cpu = coords_gpu.get()
        timings.append(("Get Coords to CPU", (time.perf_counter() - t_step11) * 1000))

        y1, y2, x1, x2 = int(coords_cpu[0]), int(coords_cpu[1]) + 1, int(coords_cpu[2]), int(coords_cpu[3]) + 1

        H, W = gray_cp.shape[:2]
        x1 = max(0, x1 - self.padding)
        y1 = max(0, y1 - self.padding)
        x2 = min(W, x2 + self.padding)
        y2 = min(H, y2 + self.padding)

        return [x1, y1, x2, y2]

    def cut_histogram(self, image_16bit: Union[cp.ndarray, np.ndarray]):
        logger.info(f"###GPU_SEGMENT_PERF### app_config.mask_his_cut_flag: {app_config.mask_his_cut_flag}")
        overall_start_time = time.perf_counter()
        timings = []

        if isinstance(image_16bit, np.ndarray):
            image_16bit = cp.asarray(image_16bit)
        cut_img = image_16bit
        logger.info(f"###GPU_SEGMENT_INFO### Input image shape: {image_16bit.shape}")
        box = self.cut_object_precise_gpu(
            image_16bit,
            timings
        )
        box_width = box[2] - box[0]
        box_height = box[3] - box[1]
        if box_height > 0 and box_width > 0:
            cut_img = image_16bit[box[1]:box[3], box[0]:box[2]]

        overall_end_time = time.perf_counter()
        total_duration_ms = (overall_end_time - overall_start_time) * 1000

        timings_log_str = " | ".join([f"{name}: {duration:.2f}ms" for name, duration in timings])
        logger.info(f"###GPU_SEGMENT_PERF### OptimizerSegmentHistogramGPU.cut_histogram total took: {total_duration_ms:.2f} ms")
        logger.info(f"###GPU_SEGMENT_DETAIL### Breakdown: {timings_log_str}")

        return cut_img
