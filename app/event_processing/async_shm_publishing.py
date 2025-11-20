import queue
import struct
import threading
import time
from multiprocessing import shared_memory

import cupy as cp
import numpy as np

from app.core.loggers import get_app_logger

logger = get_app_logger()


class AsyncSHMPublisher(threading.Thread):
    """
    Dedicated thread for publishing histogram snapshots to shared memory.

    Benefits:
    1. Removes blocking D2H transfers from main processing loop
    2. Allows viewer to run at different rate than processing
    3. Automatic frame dropping when viewer can't keep up
    4. Minimal memory overhead (2 frames buffered max)

    Design:
    - Producer (main thread): Puts GPU histogram snapshots into queue
    - Consumer (this thread): Transfers to CPU and publishes to SHM
    - Queue size: 2 (keeps only latest frames)
    """

    def __init__(self,
                 shm_name: str = "evs_hist_shm",
                 throttle_ms: int = 500,
                 queue_maxsize: int = 2):
        """
        Initialize async SHM publisher.

        Args:
            shm_name: Name of shared memory segment
            throttle_ms: Minimum ms between publishes
            queue_maxsize: Max frames to buffer (2 = keep latest + 1 pending)
        """
        super().__init__(daemon=True, name="AsyncSHMPublisher")

        self.shm_name = shm_name
        self.throttle_ms = throttle_ms

        # Queue for histogram snapshots (CuPy arrays)
        self.snapshot_queue = queue.Queue(maxsize=queue_maxsize)

        # Control
        self._stop_event = threading.Event()

        # Statistics
        self.published_count = 0
        self.dropped_count = 0
        self.transfer_times = []
        self.last_publish_time = 0

        # Shared memory handle (will be created on first publish)
        self.shm = None
        self.last_shm_size = 0

        logger.info(
            f"AsyncSHMPublisher initialized: shm={shm_name}, throttle={throttle_ms}ms, queue_size={queue_maxsize}")

    def publish_snapshot(self, histogram_buffer: cp.ndarray) -> bool:
        """
        Non-blocking snapshot submission.

        Called by main processing thread. Returns immediately.

        Args:
            histogram_buffer: CuPy array on GPU

        Returns:
            True if snapshot queued, False if queue full (frame dropped)
        """
        try:
            # Take snapshot (GPU copy, ~1-2ms)
            snapshot = histogram_buffer.copy()

            # Try to queue (non-blocking)
            self.snapshot_queue.put_nowait(snapshot)
            return True

        except queue.Full:
            # Queue full - drop this frame
            self.dropped_count += 1

            if self.dropped_count % 10 == 0:
                logger.warning(
                    f"[SHM_DROP] Dropped {self.dropped_count} frames total. "
                    f"Viewer may be slower than producer."
                )

            return False

    def run(self):
        """Main publishing loop (runs in separate thread)"""
        logger.info("AsyncSHMPublisher thread started")

        while not self._stop_event.is_set():
            try:
                # Wait for next snapshot (timeout to check stop event)
                snapshot = self.snapshot_queue.get(timeout=0.5)

                # Transfer to CPU and publish
                self._publish_snapshot_internal(snapshot)

            except queue.Empty:
                # No snapshots to publish, continue waiting
                continue

            except Exception as e:
                logger.error(f"Error in SHM publisher thread: {e}", exc_info=True)
                time.sleep(0.1)  # Avoid tight loop on persistent errors

        logger.info("AsyncSHMPublisher thread stopped")

        # Cleanup
        self._cleanup_shm()

    def _publish_snapshot_internal(self, snapshot: cp.ndarray):
        """
        Internal method to transfer GPU snapshot to SHM.

        This runs in the publisher thread, not the main thread.
        """
        start_time = time.perf_counter()

        try:
            # Check throttle
            now_ms = int(time.time() * 1000)
            if self.throttle_ms and (now_ms - self.last_publish_time) < self.throttle_ms:
                return

            # Transfer GPU → CPU (BLOCKING, but ok since we're in separate thread)
            transfer_start = time.perf_counter()
            arr = cp.asnumpy(snapshot)  # This is the expensive operation
            transfer_time = (time.perf_counter() - transfer_start) * 1000
            self.transfer_times.append(transfer_time)

            # Prepare SHM payload
            h, w = arr.shape
            dtype_code = 3  # float32
            seq = self.published_count

            # Pack header: width, height, dtype_code, sequence
            header_struct = struct.Struct("<IIBQ")
            header = header_struct.pack(w, h, dtype_code, seq)

            # Convert array to bytes
            payload = arr.tobytes(order="C")
            total_size = len(header) + len(payload)

            # Create or resize SHM if needed
            self._ensure_shm_size(total_size)

            # Write to SHM
            if self.shm:
                buf = self.shm.buf
                buf[:len(header)] = header
                buf[len(header):len(header) + len(payload)] = payload

                self.published_count += 1
                self.last_publish_time = now_ms

                # Log performance periodically
                if self.published_count % 20 == 0:
                    self._log_stats(transfer_time)

        except Exception as e:
            logger.warning(f"Failed to publish to SHM: {e}")

    def _ensure_shm_size(self, required_size: int):
        """Ensure SHM segment exists and has required size"""
        try:
            if self.shm is None:
                # Create new SHM
                try:
                    self.shm = shared_memory.SharedMemory(
                        name=self.shm_name,
                        create=False
                    )
                    logger.info(f"Connected to existing SHM: {self.shm_name}")
                except FileNotFoundError:
                    self.shm = shared_memory.SharedMemory(
                        name=self.shm_name,
                        create=True,
                        size=required_size
                    )
                    logger.info(f"Created new SHM: {self.shm_name}, size={required_size / 1024 ** 2:.2f}MB")

                self.last_shm_size = self.shm.size

            # Check if resize needed
            if required_size > self.shm.size:
                logger.info(f"Resizing SHM from {self.shm.size / 1024 ** 2:.2f}MB to {required_size / 1024 ** 2:.2f}MB")

                # Close and recreate
                self.shm.close()
                try:
                    self.shm.unlink()
                except:
                    pass

                self.shm = shared_memory.SharedMemory(
                    name=self.shm_name,
                    create=True,
                    size=required_size
                )
                self.last_shm_size = required_size

        except Exception as e:
            logger.error(f"Error managing SHM: {e}")
            self.shm = None

    def _cleanup_shm(self):
        """Cleanup shared memory on shutdown"""
        if self.shm:
            try:
                self.shm.close()
                logger.info("SHM closed successfully")
            except Exception as e:
                logger.warning(f"Error closing SHM: {e}")

    def _log_stats(self, last_transfer_time: float):
        """Log performance statistics"""
        if not self.transfer_times:
            return

        # Recent stats (last 20 transfers)
        recent = self.transfer_times[-20:]
        avg_transfer = np.mean(recent)
        max_transfer = np.max(recent)

        drop_rate = (self.dropped_count / (self.published_count + self.dropped_count + 1)) * 100

        logger.info(
            f"[SHM_STATS] Published: {self.published_count}, Dropped: {self.dropped_count} ({drop_rate:.1f}%) | "
            f"Transfer: avg={avg_transfer:.1f}ms, max={max_transfer:.1f}ms, last={last_transfer_time:.1f}ms"
        )

    def stop(self):
        """Stop publisher thread"""
        self._stop_event.set()

    def get_stats(self) -> dict:
        """Get current statistics"""
        return {
            'published_count': self.published_count,
            'dropped_count': self.dropped_count,
            'drop_rate_pct': (self.dropped_count / max(1, self.published_count + self.dropped_count)) * 100,
            'avg_transfer_ms': np.mean(self.transfer_times[-100:]) if self.transfer_times else 0,
            'queue_size': self.snapshot_queue.qsize()
        }


# Integration helper for HistogramAccThread
class SHMPublishingMixin:
    """
    Mixin to add async SHM publishing to HistogramAccThread.

    Usage:
        class HistogramAccThread(SHMPublishingMixin, threading.Thread):
            def __init__(self, ...):
                super().__init__(...)
                self._init_shm_publisher()

            def run(self):
                while not self._stop_event.is_set():
                    # ... process events ...

                    # Non-blocking publish (replaces old blocking version)
                    self._publish_histogram_async()
    """

    def _init_shm_publisher(self, shm_name: str = "evs_hist_shm", throttle_ms: int = 10):
        """Initialize async SHM publisher"""
        self.shm_publisher = AsyncSHMPublisher(
            shm_name=shm_name,
            throttle_ms=throttle_ms,
            queue_maxsize=2
        )
        self.shm_publisher.start()
        logger.info("Async SHM publisher initialized")

    def _publish_histogram_async(self):
        """
        Non-blocking histogram publish.

        Replaces the old blocking publish_histogram_to_shm() call.
        """
        if hasattr(self, 'shm_publisher') and hasattr(self, 'accumulator'):
            success = self.shm_publisher.publish_snapshot(
                self.accumulator.histogram_buffer
            )

            if not success and self.shm_publisher.dropped_count % 50 == 0:
                logger.warning(
                    "[SHM] High drop rate detected. Consider reducing throttle_ms "
                    "or improving viewer performance."
                )

    def _stop_shm_publisher(self):
        """Stop SHM publisher thread"""
        if hasattr(self, 'shm_publisher'):
            self.shm_publisher.stop()
            self.shm_publisher.join(timeout=2.0)

            # Log final stats
            stats = self.shm_publisher.get_stats()
            logger.info(
                f"[SHM_FINAL] Published: {stats['published_count']}, "
                f"Dropped: {stats['dropped_count']} ({stats['drop_rate_pct']:.1f}%)"
            )
