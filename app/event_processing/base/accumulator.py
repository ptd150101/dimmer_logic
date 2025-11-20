import time

import cupy as cp
import numpy as np

from app.core.datatypes import HistogramAccumulatorConfig
from app.core.loggers import get_app_logger

logger = get_app_logger()


class HistogramAccumulator:

    def __init__(self, config: HistogramAccumulatorConfig):
        self.config = config
        self.dtype_f32 = cp.float32
        self.dtype_f64 = cp.float64
        self.max_events = config.max_events

        # Main histogram buffer
        self.histogram_buffer = cp.zeros(
            shape=(config.max_height, config.width),
            dtype=cp.float32
        )

        self._init_single_buffer()

        self.camera_matrix = cp.asarray(config.intrinsic_setting.camera_matrix, dtype=cp.float32)
        self.dist_coeffs = cp.asarray(config.intrinsic_setting.distortion_coefficients.flatten(), dtype=cp.float32)
        self.new_camera_mtx = cp.asarray(config.intrinsic_setting.new_camera_mtx, dtype=cp.float32)
        self.perspective_matrix = cp.asarray(config.perspective_setting.matrix_perspective, dtype=cp.float32)

        self._init_flattened_perspective_lut()

        self._compile_fused_kernel()

        self.max_height = config.max_height
        self.width = config.width
        self.on_value = config.on_value
        self.off_value = config.off_value
        self.time_us_per_pixel = config.speed_setting.pixel_y
        self.correction_speed_params = config.correction_speed_params

        self.last_timestamp_us = 0
        self.circular_offset_y = self.max_height - self.config.height - 1
        self.cumulative_y_offset_px = float(self.max_height - self.config.height - 1)

        # ✅ Statistics for monitoring
        self.stats = {
            'out_of_order_timestamps': 0,
            'zero_time_deltas': 0
        }

    def _init_double_buffers(self):

        def _create_pinned_buffer(n_elements, dtype):
            itemsize = np.dtype(dtype).itemsize
            mem = cp.cuda.alloc_pinned_memory(n_elements * itemsize)
            arr = np.frombuffer(mem, dtype=dtype, count=n_elements)
            return mem, arr

        self.dev_buffers = {
            0: {
                'x': cp.empty(self.max_events, self.dtype_f32),
                'y': cp.empty(self.max_events, self.dtype_f32),
                'p': cp.empty(self.max_events, self.dtype_f32),
                't': cp.empty(self.max_events, self.dtype_f64)
            },
            1: {
                'x': cp.empty(self.max_events, self.dtype_f32),
                'y': cp.empty(self.max_events, self.dtype_f32),
                'p': cp.empty(self.max_events, self.dtype_f32),
                't': cp.empty(self.max_events, self.dtype_f64)
            }
        }

        self.host_buffers = {
            0: {
                'x': _create_pinned_buffer(self.max_events, np.float32),
                'y': _create_pinned_buffer(self.max_events, np.float32),
                'p': _create_pinned_buffer(self.max_events, np.float32),
                't': _create_pinned_buffer(self.max_events, np.float64)
            },
            1: {
                'x': _create_pinned_buffer(self.max_events, np.float32),
                'y': _create_pinned_buffer(self.max_events, np.float32),
                'p': _create_pinned_buffer(self.max_events, np.float32),
                't': _create_pinned_buffer(self.max_events, np.float64)
            }
        }

    def _init_single_buffer(self):
        """Initialize single buffer for synchronous processing"""

        def _create_pinned_buffer(n_elements, dtype):
            itemsize = np.dtype(dtype).itemsize
            mem = cp.cuda.alloc_pinned_memory(n_elements * itemsize)
            arr = np.frombuffer(mem, dtype=dtype, count=n_elements)
            return mem, arr

        # ✅ Single device buffer
        self.dev_buffer = {
            'x': cp.empty(self.max_events, self.dtype_f32),
            'y': cp.empty(self.max_events, self.dtype_f32),
            'p': cp.empty(self.max_events, self.dtype_f32),
            't': cp.empty(self.max_events, self.dtype_f64)
        }

        # ✅ Single host pinned buffer
        self.host_buffer = {
            'x': _create_pinned_buffer(self.max_events, np.float32),
            'y': _create_pinned_buffer(self.max_events, np.float32),
            'p': _create_pinned_buffer(self.max_events, np.float32),
            't': _create_pinned_buffer(self.max_events, np.float64)
        }

    def _init_flattened_perspective_lut(self):

        sensor_height = getattr(self.config, 'sensor_height', 720)
        sensor_width = getattr(self.config, 'sensor_width', 1280)

        logger.info(f"Computing flattened perspective LUT for {sensor_height}x{sensor_width} sensor...")
        start_time = time.perf_counter()

        y_coords, x_coords = cp.mgrid[0:sensor_height, 0:sensor_width]
        x_coords = x_coords.astype(cp.float32)
        y_coords = y_coords.astype(cp.float32)

        x_perspective, y_perspective = self._compute_perspective_correction(
            x_coords.ravel(), y_coords.ravel()
        )

        self.lut_h = sensor_height
        self.lut_w = sensor_width
        self.x_lut_flat = cp.ascontiguousarray(x_perspective)
        self.y_lut_flat = cp.ascontiguousarray(y_perspective)

        lut_time = (time.perf_counter() - start_time) * 1000
        logger.info(f"Flattened perspective LUT computed in {lut_time:.2f}ms - Size: {len(self.x_lut_flat)} elements")

    def _compile_fused_kernel(self):
        """Compile optimized CUDA kernel that fuses LUT + motion + histogram with warp-aggregated atomics"""

        fused_kernel_source = r'''
        extern "C" __global__
        void fused_lut_motion_histogram(
            const float* __restrict__ x_in,
            const float* __restrict__ y_in,
            const float* __restrict__ p_in,
            const double* __restrict__ t_in,
            const float* __restrict__ x_lut_flat,
            const float* __restrict__ y_lut_flat,
            float* __restrict__ histogram,
            int n_events,
            int lut_width, int lut_height,
            int hist_width, int hist_max_height,
            int circular_offset_y,
            double current_timestamp,
            double time_us_per_pixel,
            float on_value, float off_value
        ) {
            int tid = blockDim.x * blockIdx.x + threadIdx.x;
            if (tid >= n_events) return;

            float x_raw = x_in[tid];
            float y_raw = y_in[tid];

            int x_idx = (int)roundf(x_raw);
            int y_idx = (int)roundf(y_raw);

            if (x_idx < 0) x_idx = 0;
            if (x_idx >= lut_width) x_idx = lut_width - 1;
            if (y_idx < 0) y_idx = 0;
            if (y_idx >= lut_height) y_idx = lut_height - 1;

            int lut_flat_idx = y_idx * lut_width + x_idx;
            float x_corrected = x_lut_flat[lut_flat_idx];
            float y_corrected = y_lut_flat[lut_flat_idx];


            if (x_corrected < 0.0f || y_corrected < 0.0f) return;


            double time_delta = current_timestamp - t_in[tid];
            float y_motion_compensated = y_corrected - (float)(time_delta / time_us_per_pixel);


            int x_final = (int)roundf(x_corrected);
            int y_final_raw = (int)roundf(y_motion_compensated);


            if (x_final < 0 || x_final >= hist_width) return;


            int y_final = (circular_offset_y + y_final_raw) % hist_max_height;
            if (y_final < 0) y_final += hist_max_height;


            int histogram_idx = y_final * hist_width + x_final;
            float value = (p_in[tid] > 0.5f) ? on_value : off_value;


            atomicAdd(&histogram[histogram_idx], value);
        }
        '''

        try:
            self.fused_kernel = cp.RawKernel(fused_kernel_source, 'fused_lut_motion_histogram')
            logger.info("Fused CUDA kernel compiled successfully")
        except Exception as e:
            logger.error(f"Failed to compile fused CUDA kernel: {e}", exc_info=True)
            raise

    def _compute_perspective_correction(self, x, y):

        fx, fy = self.camera_matrix[0, 0], self.camera_matrix[1, 1]
        cx, cy = self.camera_matrix[0, 2], self.camera_matrix[1, 2]

        x_norm = (x - cx) / fx
        y_norm = (y - cy) / fy

        r2 = x_norm ** 2 + y_norm ** 2
        r4, r6 = r2 * r2, r2 * r2 * r2

        k1, k2, p1, p2, k3 = self.dist_coeffs[:5]

        radial_factor = 1.0 + k1 * r2 + k2 * r4 + k3 * r6
        radial_factor = cp.clip(radial_factor, 0.1, 5.0)

        dx = 2.0 * p1 * x_norm * y_norm + p2 * (r2 + 2.0 * x_norm ** 2)
        dy = p1 * (r2 + 2.0 * y_norm ** 2) + 2.0 * p2 * x_norm * y_norm

        correction_mask = r2 <= 25.0
        x_corrected = cp.where(correction_mask, x_norm / radial_factor - dx, x_norm)
        y_corrected = cp.where(correction_mask, y_norm / radial_factor - dy, y_norm)

        fx_new, fy_new = self.new_camera_mtx[0, 0], self.new_camera_mtx[1, 1]
        cx_new, cy_new = self.new_camera_mtx[0, 2], self.new_camera_mtx[1, 2]

        x_undistorted = x_corrected * fx_new + cx_new
        y_undistorted = y_corrected * fy_new + cy_new

        P = self.perspective_matrix
        x_hom = P[0, 0] * x_undistorted + P[0, 1] * y_undistorted + P[0, 2]
        y_hom = P[1, 0] * x_undistorted + P[1, 1] * y_undistorted + P[1, 2]
        w_hom = P[2, 0] * x_undistorted + P[2, 1] * y_undistorted + P[2, 2]

        w_valid = cp.abs(w_hom) >= 1e-8
        x_perspective = cp.where(w_valid, x_hom / w_hom, -1)
        y_perspective = cp.where(w_valid, y_hom / w_hom, -1)

        return x_perspective, y_perspective

    def update_cumulative_y_offset(self, current_time_us: int):
        """
        ✅ FIX BUG 3: Handle out-of-order timestamps gracefully
        """
        if self.last_timestamp_us == 0:
            self.last_timestamp_us = current_time_us
            return

        time_delta_us = current_time_us - self.last_timestamp_us

        if time_delta_us < 0:
            logger.warning(
                f"[OUT_OF_ORDER] Timestamp decreased: "
                f"current={current_time_us}, last={self.last_timestamp_us}, "
                f"delta={time_delta_us}us. Using absolute delta."
            )
            time_delta_us = abs(time_delta_us)
            self.stats['out_of_order_timestamps'] += 1

        if time_delta_us == 0:
            self.stats['zero_time_deltas'] += 1
            return

        y_offset_increment_px = (
                self.config.correction_speed_params * time_delta_us / self.time_us_per_pixel
        )
        self.cumulative_y_offset_px -= y_offset_increment_px

        # Update the circular buffer offset and the last timestamp
        self.circular_offset_y = int(self.cumulative_y_offset_px) % self.max_height
        self.last_timestamp_us = current_time_us

        logger.debug(
            f"[OFFSET_UPDATE] delta_us={time_delta_us}, "
            f"y_increment={y_offset_increment_px:.2f}px, "
            f"circular_offset_y={self.circular_offset_y}"
        )

    def process_events(self, events: np.ndarray, current_event_us: int):
        """
        ✅ OPTIONAL: Sort events by timestamp before processing
        Uncomment the sorting block if you want to ensure temporal order
        """
        n_events = len(events) if events is not None else 0

        # logger.info(f"[GPU_DRAW_CALL] process_events called with {n_events} events.")

        if events is None or n_events == 0:
            return

        # Update offset
        self.update_cumulative_y_offset(current_event_us)

        # Process batch
        if n_events > self.max_events:
            self._process_large_batch(events, current_event_us)
        else:
            self._process_batch_sync(events, current_event_us, n_events)
        # logger.info(f"[GPU_DRAW_CALL] process_events end with {n_events} events.")

    def _process_batch_sync(self, events: np.ndarray, current_ts: int, n_events: int):
        """
        ✅ SYNCHRONOUS PROCESSING: Vẽ histogram xong ngay lập tức
        """
        logger.debug(f"[GPU_SYNC] Starting synchronous processing of {n_events} events")

        # Step 1: Copy to host pinned memory
        np.copyto(self.host_buffer['x'][1][:n_events], events['x'][:n_events].astype(np.float32))
        np.copyto(self.host_buffer['y'][1][:n_events], events['y'][:n_events].astype(np.float32))
        np.copyto(self.host_buffer['p'][1][:n_events], events['p'][:n_events].astype(np.float32))
        np.copyto(self.host_buffer['t'][1][:n_events], events['t'][:n_events].astype(np.float64))

        # Step 2: H2D transfer (synchronous on default stream)
        self.dev_buffer['x'][:n_events].set(self.host_buffer['x'][1][:n_events])
        self.dev_buffer['y'][:n_events].set(self.host_buffer['y'][1][:n_events])
        self.dev_buffer['p'][:n_events].set(self.host_buffer['p'][1][:n_events])
        self.dev_buffer['t'][:n_events].set(self.host_buffer['t'][1][:n_events])

        logger.debug(f"[GPU_SYNC] H2D transfer complete")

        # Step 3: Launch kernel (synchronous on default stream)
        threads_per_block = 256
        blocks = (n_events + threads_per_block - 1) // threads_per_block

        self.fused_kernel(
            (blocks,), (threads_per_block,),
            (
                self.dev_buffer['x'],
                self.dev_buffer['y'],
                self.dev_buffer['p'],
                self.dev_buffer['t'],
                self.x_lut_flat,
                self.y_lut_flat,
                self.histogram_buffer.ravel(),
                np.int32(n_events),
                np.int32(self.lut_w),
                np.int32(self.lut_h),
                np.int32(self.width),
                np.int32(self.max_height),
                np.int32(self.circular_offset_y),
                np.float64(current_ts),
                np.float64(self.time_us_per_pixel),
                np.float32(self.on_value),
                np.float32(self.off_value)
            )
        )

        logger.debug(f"[GPU_SYNC] Kernel launch complete")

        # Step 4: ✅ Synchronize to ensure completion
        cp.cuda.Device().synchronize()

        logger.debug(f"[GPU_SYNC] Synchronization complete - histogram updated")

    def _process_large_batch(self, events: np.ndarray, current_event_us):
        """Process large batches in chunks (synchronously)"""
        n_events = len(events)
        chunk_size = self.max_events

        logger.info(
            f"[GPU_SYNC] Processing large batch: {n_events} events in {(n_events + chunk_size - 1) // chunk_size} chunks")

        for i in range(0, n_events, chunk_size):
            chunk = events[i:i + chunk_size]
            n_chunk_events = len(chunk)

            if n_chunk_events > 0:
                chunk_timestamp_us = chunk['t'][0]
                self.update_cumulative_y_offset(chunk_timestamp_us)
                self._process_batch_sync(chunk, chunk_timestamp_us, n_chunk_events)

        logger.info(f"[GPU_SYNC] Large batch processing complete")

    def flush_pending_kernel(self):
        """
        ✅ No-op for synchronous processing - everything is already flushed!
        Enhanced with defensive synchronization
        """
        logger.info("[GPU_SYNC] flush_pending_kernel() called - no-op for synchronous mode")

        # ✅ Ensure everything is synchronized (defensive programming)
        cp.cuda.Device().synchronize()

        # ✅ Extra paranoid mode: also sync null stream
        cp.cuda.Stream.null.synchronize()

        logger.info("[GPU_SYNC] Device synchronized")

    def get_histogram_object(self, start_offset_y, end_offset_y):
        """
        ✅ FIX BUG 4: Strengthen GPU synchronization before extraction
        """
        # ✅ Double-check synchronization
        cp.cuda.Device().synchronize()

        # ✅ Extra safety: sync null stream
        cp.cuda.Stream.null.synchronize()

        value = 0  # Always clear with zero

        if start_offset_y < end_offset_y:
            # Wraparound case
            part1 = self.histogram_buffer[end_offset_y:, :].copy()
            part2 = self.histogram_buffer[:start_offset_y + 1, :].copy()
            object_histogram = cp.vstack([part1, part2])

            # Clear only after copy is complete
            self.histogram_buffer[end_offset_y:, :] = value
            self.histogram_buffer[:start_offset_y + 1, :] = value

            logger.info(f"[EXTRACT] Wraparound: part1={part1.shape}, part2={part2.shape}")
        else:
            # Normal case
            object_histogram = self.histogram_buffer[end_offset_y:start_offset_y + 1, :].copy()
            self.histogram_buffer[end_offset_y:start_offset_y + 1, :] = value

            logger.info(f"[EXTRACT] Contiguous: shape={object_histogram.shape}")

        # ✅ Ensure clear is visible before returning
        cp.cuda.Device().synchronize()

        return object_histogram

    def get_offset_circle_offset_y(self, time_us: float):
        """Calculate circular buffer offset at given timestamp"""
        diff_time_us = time_us - self.last_timestamp_us

        y_offset_increment_px = (
                self.config.correction_speed_params * diff_time_us / self.time_us_per_pixel
        )

        prospective_cumulative_y = self.cumulative_y_offset_px - y_offset_increment_px
        return prospective_cumulative_y % self.max_height

    def clear(self):
        """Reset histogram accumulator"""
        logger.info("[CLEAR] Resetting histogram accumulator")
        self.last_timestamp_us = 0
        self.circular_offset_y = self.max_height - self.config.height - 1
        self.cumulative_y_offset_px = float(self.max_height - self.config.height - 1)
        self.histogram_buffer.fill(0)

        # Ensure clear is complete
        cp.cuda.Device().synchronize()

        logger.info("[CLEAR] Reset complete")

    def get_stats(self):
        """Get accumulator statistics"""
        return self.stats.copy()
