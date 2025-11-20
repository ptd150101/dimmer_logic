import os
import queue
import threading
import time
from concurrent.futures.thread import ThreadPoolExecutor

from app.core.datatypes import IOTask
from app.core.loggers import get_app_logger
from app.utils import img_utils

logger = get_app_logger()


class AsyncIOHandler:
    """Xử lý tất cả IO operations non-blocking"""

    def __init__(self, max_workers: int = 4, queue_size: int = 100):
        self.io_queue = queue.Queue(maxsize=queue_size)
        self.executor = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="AsyncIO")
        self.worker_thread = None
        self._stop_event = threading.Event()
        self.stats = {
            "tasks_completed": 0,
            "tasks_failed": 0,
            "total_io_time": 0.0
        }

    def start(self):
        self.worker_thread = threading.Thread(
            target=self._io_worker_loop,
            daemon=True,
            name="AsyncIOWorker"
        )
        self.worker_thread.start()
        logger.info("✅ AsyncIOHandler started")

    def _io_worker_loop(self):
        """Main loop xử lý IO tasks"""
        while not self._stop_event.is_set():
            try:
                task = self.io_queue.get(timeout=0.1)
                if task is None:  # Poison pill
                    break

                start_time = time.perf_counter()
                self._execute_task(task)
                elapsed = time.perf_counter() - start_time

                self.stats["tasks_completed"] += 1
                self.stats["total_io_time"] += elapsed

            except queue.Empty:
                continue
            except Exception as e:
                self.stats["tasks_failed"] += 1
                logger.error(f"❌ IO task failed: {e}", exc_info=True)

    def _execute_task(self, task: IOTask):
        """Execute specific IO task"""
        if task.task_type == "save_histogram":
            self._save_histogram_async(task)
        elif task.task_type == "send_pipe":
            self._send_pipe_async(task)
        elif task.task_type == "save_and_send":
            self._save_histogram_async(task)
            self._send_pipe_async(task)
        elif task.task_type == "detect_and_send":
            self._save_all_images_async(task)
            self._send_pipe_detection(task)
        else:
            logger.warning(f"Unknown task type: {task.task_type}")

    def _save_histogram_async(self, task: IOTask):
        """Save histogram to file (IO-bound)"""
        try:
            raw_histogram = task.data
            export_dir = task.metadata.get("export_dir")
            file_label = task.metadata.get("file_label")
            if file_label:
                base_filename = f"his_{img_utils.get_name_with_time()}_{task.object_id}_{file_label}"
            else:
                base_filename = f"his_{img_utils.get_name_with_time()}_{task.object_id}"

            his_16bit_path = os.path.join(export_dir, f"{base_filename}.png")

            # PNG encoding là IO-bound, chạy trong executor
            img_utils.save_image(raw_histogram, his_16bit_path)
            logger.info(f"💾 Saved histogram {task.object_id} to {his_16bit_path}")

            # Update task metadata với path để send pipe
            task.metadata["saved_path"] = his_16bit_path

        except Exception as e:
            logger.error(f"❌ Failed to save histogram {task.object_id}: {e}")
            raise

    def _save_all_images_async(self, task: IOTask):
        try:
            # Lấy dữ liệu từ task
            histogram_16bit_numpy = task.data
            meta = task.metadata
            result_img = meta.get("result_img")
            thumbnail_img = meta.get("thumbnail_img")
            export_dir = meta.get("export_dir")
            type_detect = meta.get("type_detect")
            time_name = meta.get("time_name")
            obj_id = task.object_id

            # Tạo đường dẫn
            heatmap_file_name = f"heatmap_{obj_id}_{time_name}.png"
            his_file_name = f"histogram_{obj_id}_{time_name}.png"

            histogram_path = os.path.join(export_dir, type_detect, 'histogram', his_file_name)
            heatmap_path = os.path.join(export_dir, type_detect, 'heatmap', heatmap_file_name)
            thumbnail_path = os.path.join(export_dir, type_detect, 'thumbnail', heatmap_file_name)

            # Lưu ảnh (các hàm này là IO-bound)
            img_utils.save_image(histogram_16bit_numpy, histogram_path)
            img_utils.save_image(result_img, heatmap_path)
            img_utils.save_image(thumbnail_img, thumbnail_path)
            logger.info(f"💾 Saved all images for object {obj_id}")

            # Cập nhật metadata để hàm send_pipe có thể dùng
            task.metadata["histogram_path"] = histogram_path
            task.metadata["heatmap_path"] = heatmap_path

        except Exception as e:
            logger.error(f"❌ Failed to save images for object {obj_id}: {e}")
            raise

    def _send_pipe_detection(self, task: IOTask):
        try:
            meta = task.metadata
            client = meta.get("client")

            if client:
                data = {
                    "histogram_path": meta.get("histogram_path"),
                    "detect_histogram_path": meta.get("heatmap_path"),
                    "detect_time": meta.get("detect_time"),
                    "type_detect": meta.get("type_detect")
                }
                client.send(
                    screen=meta.get("screen"),
                    status_code="D020",
                    data=data
                )
                logger.debug(f"📤 Sent pipe message for object {task.object_id}")
        except Exception as e:
            logger.error(f"❌ Failed to send pipe for {task.object_id}: {e}")

    def _send_pipe_async(self, task: IOTask):
        """Send data through named pipe (IO-bound)"""
        try:
            client = task.metadata.get("client")
            screen = task.metadata.get("screen")
            saved_path = task.metadata.get("saved_path")

            if client and saved_path:
                client.send(
                    screen=screen,
                    status_code="D005",
                    data=saved_path
                )
                logger.debug(f"📤 Sent pipe message for object {task.object_id}")
        except Exception as e:
            logger.error(f"❌ Failed to send pipe for {task.object_id}: {e}")

    def submit_task(self, task: IOTask, block: bool = False):
        """Submit IO task to queue"""
        try:
            if block:
                self.io_queue.put(task)
            else:
                self.io_queue.put_nowait(task)
        except queue.Full:
            logger.warning(f"⚠️ IO queue full, dropping task for object {task.object_id}")
            self.stats["tasks_failed"] += 1

    def get_stats(self) -> dict:
        """Get performance statistics"""
        avg_time = (self.stats["total_io_time"] / self.stats["tasks_completed"]
                    if self.stats["tasks_completed"] > 0 else 0)
        return {
            **self.stats,
            "average_io_time": avg_time,
            "queue_size": self.io_queue.qsize()
        }

    def stop(self, timeout: float = 5.0):
        """Graceful shutdown"""
        logger.info("🛑 Stopping AsyncIOHandler...")
        self._stop_event.set()

        # Wait for queue to drain
        start_time = time.time()
        while not self.io_queue.empty() and (time.time() - start_time) < timeout:
            time.sleep(0.1)

        # Poison pill
        self.io_queue.put(None)

        if self.worker_thread:
            self.worker_thread.join(timeout=timeout)

        self.executor.shutdown(wait=True)
        logger.info(f"✅ AsyncIOHandler stopped. Stats: {self.get_stats()}")
