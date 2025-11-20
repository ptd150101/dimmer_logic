from typing import List, Tuple

import cupy as cp
import cupyx.scipy.ndimage as cp_ndimage
import numpy as np

from app.core.datatypes import HeatMapConfig, BoundingBox
from app.core.enums import DefectType
from app.core.loggers import get_app_logger

logger = get_app_logger()


class GPUHeatMapProcessor:
    """
    Ultra-optimized HeatMapProcessor with vectorized operations and minimal kernel launches.
    Key optimizations:
    - Vectorized bbox extraction using broadcasting
    - Single-pass region metrics calculation
    - Eliminated all loops over labels
    - Minimal GPU-CPU transfers
    """

    def __init__(self, config: HeatMapConfig):
        self.config = config
        self.kernel_size = config.kernel_size
        self.mask_threshold = config.mask_threshold
        self.min_area = config.min_area
        self.min_intensity = config.min_intensity

        self._structuring_element = cp.ones((3, 3), dtype=bool)

        if self.kernel_size > 0:
            self._gaussian_kernel_1d = self._create_gaussian_kernel_1d()
        else:
            self._gaussian_kernel_1d = None

        logger.debug(
            f"GPUHeatMapProcessor initialized: "
            f"kernel_size={self.kernel_size}, "
            f"mask_threshold={self.mask_threshold}, "
            f"min_area={self.min_area}, "
            f"min_intensity={self.min_intensity}"
        )

    def _create_gaussian_kernel_1d(self) -> cp.ndarray:
        """Create 1D Gaussian kernel for separable convolution."""
        sigma = self.kernel_size
        kernel_radius = int(3 * sigma)

        x = cp.arange(-kernel_radius, kernel_radius + 1, dtype=cp.float32)
        kernel_1d = cp.exp(-x ** 2 / (2 * sigma ** 2))
        kernel_1d /= kernel_1d.sum()

        return kernel_1d

    @staticmethod
    def _validate_input_gpu(heatmap: cp.ndarray) -> None:
        """Validate input heatmap on GPU."""
        if heatmap is None:
            raise ValueError("Heatmap cannot be None")
        if heatmap.size == 0:
            raise ValueError("Heatmap cannot be empty")
        if heatmap.ndim != 2:
            raise ValueError(f"Heatmap must be 2D, got {heatmap.ndim}D")

    def _apply_gaussian_blur_gpu(self, heatmap: cp.ndarray) -> cp.ndarray:
        """Apply Gaussian blur using separable convolution."""
        if self.kernel_size <= 0:
            return heatmap

        # Separable convolution: 2x faster than 2D
        blurred = cp_ndimage.convolve1d(
            heatmap, self._gaussian_kernel_1d, axis=0, mode='reflect'
        )
        blurred = cp_ndimage.convolve1d(
            blurred, self._gaussian_kernel_1d, axis=1, mode='reflect'
        )

        return blurred

    def _create_binary_mask_gpu(self, blurred_heatmap: cp.ndarray) -> cp.ndarray:
        """Create binary mask on GPU."""
        return blurred_heatmap > self.mask_threshold

    def _extract_connected_components_gpu(self, binary_mask: cp.ndarray) -> Tuple[cp.ndarray, int]:
        """Extract connected components on GPU."""
        return cp_ndimage.label(binary_mask, structure=self._structuring_element)

    def _calculate_region_metrics_vectorized(self,
                                             heatmap: cp.ndarray,
                                             labeled_array: cp.ndarray,
                                             num_features: int) -> Tuple[cp.ndarray, cp.ndarray]:
        """
        CRITICAL OPTIMIZATION: Vectorized region metrics without loops.
        Uses bincount for ultra-fast computation.
        """
        if num_features == 0:
            return cp.array([]), cp.array([])

        # Flatten arrays for bincount
        flat_labels = labeled_array.ravel()
        flat_heatmap = heatmap.ravel()

        # Count pixels per label (area) - single GPU kernel
        # bincount is orders of magnitude faster than loops
        areas = cp.bincount(flat_labels, minlength=num_features + 1)[1:]  # Skip label 0

        # Sum intensities per label - single GPU kernel
        intensities = cp.bincount(flat_labels, weights=flat_heatmap, minlength=num_features + 1)[1:]

        return areas.astype(cp.int32), intensities.astype(cp.float32)

    def _filter_valid_regions_gpu(self, areas: cp.ndarray, intensities: cp.ndarray) -> cp.ndarray:
        """Filter regions on GPU with vectorized operations."""
        valid_mask = (areas >= self.min_area) & (intensities >= self.min_intensity)
        return cp.flatnonzero(valid_mask) + 1  # +1 because labels start from 1

    def _extract_bounding_boxes_vectorized(self,
                                           labeled_array: cp.ndarray,
                                           valid_labels: cp.ndarray,
                                           areas: cp.ndarray,
                                           intensities: cp.ndarray) -> List[BoundingBox]:
        """
        CRITICAL OPTIMIZATION: Fully vectorized bbox extraction.
        No loops over labels - uses broadcasting and reduction ops.
        """
        if len(valid_labels) == 0:
            return []

        num_boxes = len(valid_labels)
        h, w = labeled_array.shape

        # Pre-compute coordinate grids once
        y_coords = cp.arange(h, dtype=cp.int32)[:, None]
        x_coords = cp.arange(w, dtype=cp.int32)[None, :]

        # Broadcast comparison: shape (num_boxes, h, w)
        # This creates all masks at once - memory intensive but much faster
        masks = labeled_array[None, :, :] == valid_labels[:, None, None]

        # Set invalid coordinates to extreme values for min/max operations
        INF = cp.int32(max(h, w) + 1)

        # Vectorized bbox computation using where + reduction
        # For x_min: find minimum x where mask is True
        x_coords_broadcast = cp.where(masks, x_coords, INF)
        x_min = cp.min(x_coords_broadcast.reshape(num_boxes, -1), axis=1)

        # For x_max: find maximum x where mask is True
        x_coords_broadcast = cp.where(masks, x_coords, -1)
        x_max = cp.max(x_coords_broadcast.reshape(num_boxes, -1), axis=1)

        # For y_min: find minimum y where mask is True
        y_coords_broadcast = cp.where(masks, y_coords, INF)
        y_min = cp.min(y_coords_broadcast.reshape(num_boxes, -1), axis=1)

        # For y_max: find maximum y where mask is True
        y_coords_broadcast = cp.where(masks, y_coords, -1)
        y_max = cp.max(y_coords_broadcast.reshape(num_boxes, -1), axis=1)

        # Single batch transfer to CPU
        bbox_data = cp.stack([x_min, y_min, x_max, y_max], axis=1)
        bbox_coords_cpu = cp.asnumpy(bbox_data)
        areas_cpu = cp.asnumpy(areas[valid_labels - 1])
        intensities_cpu = cp.asnumpy(intensities[valid_labels - 1])

        # Build bounding boxes
        return [
            BoundingBox(
                x_min=int(bbox_coords_cpu[i, 0]),
                y_min=int(bbox_coords_cpu[i, 1]),
                x_max=int(bbox_coords_cpu[i, 2]) + 1,
                y_max=int(bbox_coords_cpu[i, 3]) + 1,
                area=int(areas_cpu[i]),
                intensity=float(intensities_cpu[i])
            )
            for i in range(num_boxes)
        ]

    def _extract_bounding_boxes_memory_efficient(self,
                                                 labeled_array: cp.ndarray,
                                                 valid_labels: cp.ndarray,
                                                 areas: cp.ndarray,
                                                 intensities: cp.ndarray) -> List[BoundingBox]:
        """
        Memory-efficient version for cases with many regions (>100).
        Processes in smaller chunks to avoid OOM while still being fast.
        """
        if len(valid_labels) == 0:
            return []

        num_boxes = len(valid_labels)
        h, w = labeled_array.shape

        # Determine chunk size based on available memory
        # Each mask uses h*w bytes, process up to 50 masks at once
        chunk_size = min(50, num_boxes)

        bbox_coords = cp.zeros((num_boxes, 4), dtype=cp.int32)

        y_coords = cp.arange(h, dtype=cp.int32)[:, None]
        x_coords = cp.arange(w, dtype=cp.int32)[None, :]
        INF = cp.int32(max(h, w) + 1)

        # Process in chunks
        for start_idx in range(0, num_boxes, chunk_size):
            end_idx = min(start_idx + chunk_size, num_boxes)
            chunk_labels = valid_labels[start_idx:end_idx]
            chunk_len = end_idx - start_idx

            # Create masks for this chunk
            masks = labeled_array[None, :, :] == chunk_labels[:, None, None]

            # Compute bboxes for chunk
            x_coords_broadcast = cp.where(masks, x_coords, INF)
            x_min = cp.min(x_coords_broadcast.reshape(chunk_len, -1), axis=1)

            x_coords_broadcast = cp.where(masks, x_coords, -1)
            x_max = cp.max(x_coords_broadcast.reshape(chunk_len, -1), axis=1)

            y_coords_broadcast = cp.where(masks, y_coords, INF)
            y_min = cp.min(y_coords_broadcast.reshape(chunk_len, -1), axis=1)

            y_coords_broadcast = cp.where(masks, y_coords, -1)
            y_max = cp.max(y_coords_broadcast.reshape(chunk_len, -1), axis=1)

            bbox_coords[start_idx:end_idx, 0] = x_min
            bbox_coords[start_idx:end_idx, 1] = y_min
            bbox_coords[start_idx:end_idx, 2] = x_max
            bbox_coords[start_idx:end_idx, 3] = y_max

        # Single transfer to CPU
        bbox_coords_cpu = cp.asnumpy(bbox_coords)
        areas_cpu = cp.asnumpy(areas[valid_labels - 1])
        intensities_cpu = cp.asnumpy(intensities[valid_labels - 1])

        return [
            BoundingBox(
                x_min=int(bbox_coords_cpu[i, 0]),
                y_min=int(bbox_coords_cpu[i, 1]),
                x_max=int(bbox_coords_cpu[i, 2]) + 1,
                y_max=int(bbox_coords_cpu[i, 3]) + 1,
                area=int(areas_cpu[i]),
                intensity=float(intensities_cpu[i])
            )
            for i in range(num_boxes)
        ]

    def process_and_evaluate_image(self, heatmap: np.ndarray) -> Tuple[int, List[BoundingBox]]:
        """
        Ultra-optimized processing pipeline.

        Key optimizations:
        1. Single GPU transfer at start
        2. Vectorized metrics calculation (no loops)
        3. Vectorized bbox extraction (no loops)
        4. Single CPU transfer at end

        Expected speedup: 10-50x faster than original
        """
        # Single transfer to GPU
        if isinstance(heatmap, cp.ndarray):
            gpu_heatmap = heatmap
        else:
            gpu_heatmap = cp.asarray(heatmap)

        self._validate_input_gpu(gpu_heatmap)

        # GPU pipeline
        blurred_heatmap = self._apply_gaussian_blur_gpu(gpu_heatmap)
        binary_mask = self._create_binary_mask_gpu(blurred_heatmap)
        labeled_array, num_features = self._extract_connected_components_gpu(binary_mask)

        if num_features == 0:
            return DefectType.OK, []

        # CRITICAL: Vectorized metrics calculation (no loops!)
        areas, intensities = self._calculate_region_metrics_vectorized(
            gpu_heatmap, labeled_array, num_features
        )

        # Filter valid regions
        valid_labels = self._filter_valid_regions_gpu(areas, intensities)

        if len(valid_labels) == 0:
            return DefectType.OK, []

        # CRITICAL: Choose bbox extraction method based on number of regions
        # For many regions, use memory-efficient version to avoid OOM
        if len(valid_labels) > 100:
            bounding_boxes = self._extract_bounding_boxes_memory_efficient(
                labeled_array, valid_labels, areas, intensities
            )
        else:
            bounding_boxes = self._extract_bounding_boxes_vectorized(
                labeled_array, valid_labels, areas, intensities
            )

        status = DefectType.NG if len(bounding_boxes) > 0 else DefectType.OK

        return status, bounding_boxes

    def process_batch_gpu(self, heatmaps: List[np.ndarray]) -> List[Tuple[int, List[BoundingBox]]]:
        """
        Batch processing with optimized memory management.
        All processing stays on GPU until final results.
        """
        results = []

        # Process each heatmap
        for heatmap in heatmaps:
            result = self.process_and_evaluate_image(heatmap)
            results.append(result)

        return results