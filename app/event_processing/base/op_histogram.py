import time
from typing import Optional, Dict, List

import cupy as cp
import numpy as np

from app.core.datatypes import OptimizedHisConfig
from app.core.loggers import get_app_logger

logger = get_app_logger()


class OptimizedHistogramAccumulator:

    def __init__(self, config: OptimizedHisConfig):
        self.config = config
        self.device = cp.cuda.Device()

        self.stats = {
            'batches_processed': 0,
            'total_events': 0,
            'total_time_ms': 0.0,
            'gpu_utilization_samples': [],
            'stream_wait_time_ms': 0.0,
            'backpressure_count': 0
        }

        # Initialize all components
        self._init_streams()
        self._init_triple_buffers()
        self._init_gpu_data()
        self._compile_optimized_kernels()
        # State tracking
        self.time_us_per_pixel = config.speed_setting.pixel_y
        self.correction_speed_params = config.correction_speed_params

        self.current_buffer_idx = 0
        self.last_timestamp_us = 0
        self.circular_offset_y = config.max_height - config.height - 1
        self.cumulative_y_offset_px = float(config.max_height - config.height - 1)

        logger.info(f"OptimizedHistogramAccumulator initialized with {config.num_streams} streams")

    def _init_streams(self):
        """Initialize CUDA streams for async operations"""
        self.streams = [cp.cuda.Stream(non_blocking=True) for _ in range(self.config.num_streams)]
        self.compute_stream = cp.cuda.Stream(non_blocking=True)
        logger.info(f"Created {len(self.streams)} compute streams")

    def _init_triple_buffers(self):
        """Initialize triple buffers for pipelining"""

        def create_pinned_buffer(n_elements, dtype):
            itemsize = np.dtype(dtype).itemsize
            mem = cp.cuda.alloc_pinned_memory(n_elements * itemsize)
            arr = np.frombuffer(mem, dtype=dtype, count=n_elements)
            return mem, arr

        self.buffers = []
        for i in range(self.config.num_streams):
            buffer = {
                'stream': self.streams[i],
                'status': 'ready',
                'event': cp.cuda.Event(),
                'last_submit_time': 0,

                'host': {
                    'x_mem': create_pinned_buffer(self.config.max_events, np.float32),
                    'y_mem': create_pinned_buffer(self.config.max_events, np.float32),
                    'p_mem': create_pinned_buffer(self.config.max_events, np.float32),
                    't_mem': create_pinned_buffer(self.config.max_events, np.float64),
                    'correction_y_offset_mem': create_pinned_buffer(self.config.max_events, np.int32),
                },

                'device': {
                    'x': cp.empty(self.config.max_events, dtype=cp.float32),
                    'y': cp.empty(self.config.max_events, dtype=cp.float32),
                    'p': cp.empty(self.config.max_events, dtype=cp.float32),
                    't': cp.empty(self.config.max_events, dtype=cp.float64),
                    'correction_y_offset': cp.empty(self.config.max_events, dtype=cp.int32),
                }
            }
            self.buffers.append(buffer)

        logger.info(f"Triple buffers initialized with {self.config.max_events} events each")

    def _init_gpu_data(self):
        self.histogram_buffer = cp.zeros((self.config.max_height, self.config.width), dtype=cp.float32)
        self.camera_matrix = cp.asarray(self.config.intrinsic_setting.camera_matrix, dtype=cp.float32)
        self.dist_coeffs = cp.asarray(self.config.intrinsic_setting.distortion_coefficients.flatten(), dtype=cp.float32)
        self.new_camera_mtx = cp.asarray(self.config.intrinsic_setting.new_camera_mtx, dtype=cp.float32)
        self.perspective_matrix = cp.asarray(self.config.perspective_setting.matrix_perspective, dtype=cp.float32)
        self._init_flattened_perspective_lut()

    def _init_flattened_perspective_lut(self):
        sensor_width = getattr(self.config, 'sensor_width', 1280)
        sensor_height = getattr(self.config, 'sensor_height', 720)
        logger.info(f"Computing flattened perspective LUT for {sensor_height}x{sensor_width} sensor...")
        start_time = time.perf_counter()
        y_coords, x_coords = cp.mgrid[0:sensor_height, 0:sensor_width]
        x_coords, y_coords = x_coords.astype(cp.float32), y_coords.astype(cp.float32)
        x_perspective, y_perspective = self._apply_distortion_correction(x_coords.ravel(), y_coords.ravel())
        self.lut_h, self.lut_w = sensor_height, sensor_width
        self.x_lut_flat = cp.ascontiguousarray(x_perspective)
        self.y_lut_flat = cp.ascontiguousarray(y_perspective)
        lut_time = (time.perf_counter() - start_time) * 1000
        logger.info(f"Flattened perspective LUT computed in {lut_time:.2f}ms")

    def _apply_distortion_correction(self, x, y):
        fx, fy = self.camera_matrix[0, 0], self.camera_matrix[1, 1]
        cx, cy = self.camera_matrix[0, 2], self.camera_matrix[1, 2]
        x_norm, y_norm = (x - cx) / fx, (y - cy) / fy
        r2 = x_norm ** 2 + y_norm ** 2
        k1, k2, p1, p2, k3 = self.dist_coeffs[:5]
        radial_factor = 1.0 + k1 * r2 + k2 * (r2**2) + k3 * (r2**3)
        dx = 2.0 * p1 * x_norm * y_norm + p2 * (r2 + 2.0 * x_norm ** 2)
        dy = p1 * (r2 + 2.0 * y_norm ** 2) + 2.0 * p2 * x_norm * y_norm
        x_corrected, y_corrected = x_norm / radial_factor - dx, y_norm / radial_factor - dy
        fx_new, fy_new = self.new_camera_mtx[0, 0], self.new_camera_mtx[1, 1]
        cx_new, cy_new = self.new_camera_mtx[0, 2], self.new_camera_mtx[1, 2]
        x_undist, y_undist = x_corrected * fx_new + cx_new, y_corrected * fy_new + cy_new
        P = self.perspective_matrix
        x_hom = P[0, 0] * x_undist + P[0, 1] * y_undist + P[0, 2]
        y_hom = P[1, 0] * x_undist + P[1, 1] * y_undist + P[1, 2]
        w_hom = P[2, 0] * x_undist + P[2, 1] * y_undist + P[2, 2]
        w_valid = cp.abs(w_hom) >= 1e-8
        return cp.where(w_valid, x_hom / w_hom, -1), cp.where(w_valid, y_hom / w_hom, -1)

    def _compile_optimized_kernels(self):
        kernel_source = r'''
        extern "C" __global__
        void true_batch_histogram_kernel(
            const float* __restrict__ x_in, const float* __restrict__ y_in, const float* __restrict__ p_in, const double* __restrict__ t_in,
            const int* __restrict__ correction_y_offsets,
            const float* __restrict__ x_lut, const float* __restrict__ y_lut,
            float* __restrict__ histogram,
            int n_events, int lut_width, int lut_height, int hist_width, int hist_max_height,
            int base_y_offset,
            double current_timestamp, double time_us_per_pixel, float on_value, float off_value
        ) {
            int tid = blockDim.x * blockIdx.x + threadIdx.x;
            if (tid >= n_events) return;

            float x_raw = x_in[tid];
            float y_raw = y_in[tid];

            int x_idx = (int)roundf(x_raw);
            int y_idx = (int)roundf(y_raw);

            if (x_idx < 0 || x_idx >= lut_width || y_idx < 0 || y_idx >= lut_height) return;

            int lut_flat_idx = y_idx * lut_width + x_idx;
            float x_corrected = x_lut[lut_flat_idx];
            float y_corrected = y_lut[lut_flat_idx];

            if (x_corrected < 0.0f) return;

            double time_delta = current_timestamp - t_in[tid];
            float y_motion_compensated = y_corrected;

            int x_final = (int)roundf(x_corrected);
            if (x_final < 0 || x_final >= hist_width) return;

            int corrected_base_offset = base_y_offset - correction_y_offsets[tid];
            int y_final_raw = (int)roundf(y_motion_compensated);
            int y_final = (corrected_base_offset + y_final_raw) % hist_max_height;
            if (y_final < 0) y_final += hist_max_height;

            int histogram_idx = y_final * hist_width + x_final;
            float value = (p_in[tid] > 0.5f) ? on_value : off_value;
            
            atomicAdd(&histogram[histogram_idx], value);
        }
        '''
        self.true_batch_kernel = cp.RawKernel(kernel_source, 'true_batch_histogram_kernel')
        logger.info("True batch CUDA kernel compiled successfully")

    def update_cumulative_y_offset(self, current_time_us: int):
        if self.last_timestamp_us == 0:
            self.last_timestamp_us = current_time_us
            return
        time_delta_us = current_time_us - self.last_timestamp_us
        if time_delta_us <= 0:
            if time_delta_us < 0: logger.warning(f"[OUT_OF_ORDER] Timestamp decreased by {abs(time_delta_us)}us.")
            return
        y_offset_increment_px = (self.correction_speed_params * time_delta_us / self.time_us_per_pixel)
        self.cumulative_y_offset_px -= y_offset_increment_px
        self.circular_offset_y = int(self.cumulative_y_offset_px) % self.config.max_height
        self.last_timestamp_us = current_time_us

    def process_true_batch_async(self, events: np.ndarray, correction_y_offsets: np.ndarray, base_y_offset: int, current_timestamp_us: int) -> bool:
        n_events = len(events)
        if n_events == 0: return True
        if n_events > self.config.max_events:
            logger.error(f"Attempted to submit {n_events} events, which exceeds max_events {self.config.max_events}. This should not happen with slicing.")
            return False

        buffer_idx = self._get_available_buffer(wait_if_busy=False)
        if buffer_idx is None:
            logger.warning("All buffers busy - applying backpressure")
            self.stats['backpressure_count'] += 1
            return False

        buffer, stream = self.buffers[buffer_idx], self.buffers[buffer_idx]['stream']
        buffer['status'] = 'transferring'
        try:
            with stream:
                # Copy event data
                for key in ['x', 'y', 'p', 't']:
                    np.copyto(buffer['host'][f'{key}_mem'][1][:n_events], events[key][:n_events])
                    buffer['device'][key][:n_events].set(buffer['host'][f'{key}_mem'][1][:n_events], stream=stream)
                # Copy correction offset data
                np.copyto(buffer['host']['correction_y_offset_mem'][1][:n_events], correction_y_offsets[:n_events])
                buffer['device']['correction_y_offset'][:n_events].set(buffer['host']['correction_y_offset_mem'][1][:n_events], stream=stream)

                buffer['status'] = 'computing'
                threads_per_block = self.config.kernel_threads_per_block
                blocks = (n_events + threads_per_block - 1) // threads_per_block
                self.true_batch_kernel(
                    (blocks,), (threads_per_block,),
                    (buffer['device']['x'], buffer['device']['y'], buffer['device']['p'], buffer['device']['t'],
                     buffer['device']['correction_y_offset'], self.x_lut_flat, self.y_lut_flat, self.histogram_buffer.ravel(),
                     np.int32(n_events), np.int32(self.lut_w), np.int32(self.lut_h), np.int32(self.config.width), np.int32(self.config.max_height),
                     np.int32(base_y_offset),
                     np.float64(current_timestamp_us), np.float64(self.time_us_per_pixel), np.float32(self.config.on_value), np.float32(self.config.off_value))
                )
                buffer['event'].record(stream=stream)
        except Exception as e:
            logger.error(f"Error in true batch async processing: {e}", exc_info=True)
            buffer['status'] = 'ready'
            return False
        return True

    def get_offset_circle_offset_y(self, time_us: float) -> int:
        diff_time_us = time_us - self.last_timestamp_us
        y_offset_increment_px = (self.correction_speed_params * diff_time_us / self.time_us_per_pixel)
        prospective_cumulative_y = self.cumulative_y_offset_px - y_offset_increment_px
        offset = int(prospective_cumulative_y) % self.config.max_height
        return offset if offset >= 0 else offset + self.config.max_height

    def get_stateless_offset_y(self, object_start_us: int, target_us: int) -> int:
        """
        Calculates the circular Y offset for a target timestamp in a stateless manner,
        depending only on the object's start time and configuration.
        """
        # This is the absolute starting line for any object, determined by config.
        initial_y_position = float(self.config.max_height - self.config.height - 1)

        # Calculate the time elapsed since the very beginning of the object.
        time_delta_us = target_us - object_start_us

        # Calculate how many pixels the conveyor has moved in that time.
        y_increment_px = (self.correction_speed_params * time_delta_us / self.time_us_per_pixel)

        # The new Y position is the initial position minus the movement.
        prospective_y = initial_y_position - y_increment_px

        # Apply circular buffer logic.
        offset = int(prospective_y) % self.config.max_height
        if offset < 0:
            offset += self.config.max_height
        return offset

    def get_histogram_object(self, start_offset_y: int, end_offset_y: int, wait=True) -> cp.ndarray:
        if wait: self.wait_all_streams()
        start_offset_y, end_offset_y = int(start_offset_y) % self.config.max_height, int(end_offset_y) % self.config.max_height
        if start_offset_y < 0: start_offset_y += self.config.max_height
        if end_offset_y < 0: end_offset_y += self.config.max_height

        if start_offset_y < end_offset_y:
            part1, part2 = self.histogram_buffer[end_offset_y:, :].copy(), self.histogram_buffer[:start_offset_y + 1, :].copy()
            object_histogram = cp.vstack([part1, part2])
            self.histogram_buffer[end_offset_y:, :], self.histogram_buffer[:start_offset_y + 1, :] = 0, 0
        else:
            object_histogram = self.histogram_buffer[end_offset_y:start_offset_y + 1, :].copy()
            self.histogram_buffer[end_offset_y:start_offset_y + 1, :] = 0
        return object_histogram

    def _get_available_buffer(self, wait_if_busy: bool = False, timeout_ms: float = 1000) -> Optional[int]:
        start_time = time.perf_counter()
        while True:
            for i, buffer in enumerate(self.buffers):
                if buffer['status'] == 'ready' or (buffer['status'] == 'computing' and buffer['event'].done):
                    buffer['status'] = 'ready'
                    return i
            if not wait_if_busy or (time.perf_counter() - start_time) * 1000 >= timeout_ms:
                return None
            time.sleep(0.001)

    def wait_all_streams(self):
        for buffer in self.buffers:
            buffer['stream'].synchronize()
            buffer['status'] = 'ready'

    def clear(self):
        self.wait_all_streams()
        self.last_timestamp_us = 0
        self.circular_offset_y = self.config.max_height - self.config.height - 1
        self.cumulative_y_offset_px = float(self.config.max_height - self.config.height - 1)
        self.histogram_buffer.fill(0)
        logger.info("[CLEAR] Histogram and state reset complete")

    def __enter__(self): return self
    def __exit__(self, exc_type, exc_val, exc_tb): self.cleanup()
    def cleanup(self):
        logger.info("Cleaning up optimized accumulator...")
        self.wait_all_streams()
        cp.get_default_memory_pool().free_all_blocks()
        logger.info("Cleanup complete")
