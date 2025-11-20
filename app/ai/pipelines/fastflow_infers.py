import gc
import os.path
import queue
import threading
import time

import numpy as np
import torch
from torch.nn import functional as F
from tqdm import tqdm

from app.ai.pipelines.fastflow_trainers import FastFlowTrainer
from app.ai.pipelines.heatmap_processor import GPUHeatMapProcessor
from app.ai.pipelines.utils.dynamic_batching import run_gen_patch_gpu_optimized
from app.ai.pipelines.utils.gpu_manager import NoOpGPUMemoryManager
from app.core.constants import INT16_MAX_VALUE
from app.core.datatypes import HeatMapConfig, InferSetting
from app.core.enums import LearnMethod
from app.core.loggers import get_app_logger
from app.utils import patch_utils, img_utils

if torch.cuda.is_available():
    import cupy as cp  # CuPy

logger = get_app_logger()


class FastFlowInfer:

    def __init__(self,
                 setting: InferSetting,
                 heatmap_config: HeatMapConfig):
        self.heatmap_processor = GPUHeatMapProcessor(
            heatmap_config
        )
        self.is_gpu_ava = torch.cuda.is_available()
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        self.setting = setting

        self.load_model()
        # Statistics
        self.inference_count = 0
        self.total_inference_time = 0.0
        self.cleanup_interval = 30

    def load_model(self):
        if self.setting.learn_method == LearnMethod.PATCH:
            if self.setting.m1_weight_path is None or not os.path.exists(self.setting.m1_weight_path):
                logger.error("Not found m1_weight_path")
                exit(1)

            self.m1, self.global_size = FastFlowTrainer.load_model_weight(self.setting.m1_weight_path, use_cache=True)
            self.m1 = self.m1.to(self.device)
            self.m1.eval()
        elif self.setting.learn_method == LearnMethod.PARALLEL:
            if self.setting.m1_weight_path is None or not os.path.exists(self.setting.m1_weight_path):
                logger.error("Not found m1_weight_path")
                exit(1)
            self.m1, self.global_size = FastFlowTrainer.load_model_weight(self.setting.m1_weight_path, use_cache=True)
            self.m1 = self.m1.to(self.device)
            if self.setting.m2_weight_path is None or not os.path.exists(self.setting.m2_weight_path):
                logger.error("Not found m2_weight_path")
                exit(1)
            self.m2, self.global_size = FastFlowTrainer.load_model_weight(self.setting.m2_weight_path, use_cache=True)
            self.m2 = self.m2.to(self.device)
            self.m1.eval()
            self.m2.eval()

    @staticmethod
    def run_gen_patch_gpu(model, img_16bit: cp.ndarray, input_size, patch_size, overlap, return_cpu: bool = False):

        inference_batch_size = 10

        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        img = cp.stack([img_16bit] * 3, axis=-1)
        img = img.astype(cp.float32) / INT16_MAX_VALUE

        img_tensor = torch.as_tensor(img, device=device).permute(2, 0, 1).unsqueeze(0)
        patches = patch_utils.extract_patches_torch(img_tensor, patch_size, overlap)

        b, num_patches, patch_dim = patches.shape
        c_in = patch_dim // (patch_size * patch_size)
        processed_patch_maps_gpu = []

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
                processed_patch_maps_gpu.append(batch_output)
        all_processed_gpu = torch.cat(processed_patch_maps_gpu, dim=1)
        anomaly_map = patch_utils.reconstruct_patches_torch(all_processed_gpu, img_16bit.shape, patch_size, overlap)
        anomaly_map = anomaly_map.squeeze(0).squeeze(0)
        if return_cpu:
            anomaly_map_np = anomaly_map.cpu().numpy()
            return anomaly_map_np
        return anomaly_map

    @staticmethod
    def run_gen_patch_cpu(model, img_16bit, input_size, patch_size, overlap, return_cpu: bool = False):
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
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
        anomaly_map = patch_utils.reconstruct_patches_torch(all_processed, img_16bit.shape, patch_size, overlap)
        anomaly_map = anomaly_map.squeeze(0).squeeze(0)
        if return_cpu:
            anomaly_map_np = anomaly_map.cpu()
            return anomaly_map_np
        return anomaly_map

    def process_heatmap(self, obj_data, gray_image_16bit):
        with NoOpGPUMemoryManager():
            try:
                t1 = time.perf_counter()
                if self.global_size is not None:
                    global_h, global_w = self.global_size
                    gray_image_16bit = img_utils.apply_img_to_window_gpu(gray_image_16bit, (global_h, global_w))

                m1_anomaly_map = run_gen_patch_gpu_optimized(
                    self.m1,
                    gray_image_16bit,
                    self.setting.m1_input_size,
                    self.setting.m1_patch_size,
                    self.setting.overlap,
                    use_streams=True,
                    show_progress=False
                )
                if self.setting.learn_method == LearnMethod.PATCH:
                    combine_map_tensor = m1_anomaly_map
                elif self.setting.learn_method == LearnMethod.PARALLEL:
                    m2_anomaly_map = run_gen_patch_gpu_optimized(
                        self.m2,
                        gray_image_16bit,
                        self.setting.m2_input_size,
                        self.setting.m2_patch_size,
                        self.setting.overlap,
                        use_streams=True,
                        show_progress=False
                    )
                    combine_map_tensor = img_utils.combine_anomaly_map_gpu(
                        m1_anomaly_map,
                        m2_anomaly_map,
                        self.setting.combine_method
                    )
                    del m2_anomaly_map
                else:
                    raise ValueError("Unsupported learn_method.")

                del m1_anomaly_map
                combine_map_gpu = cp.asarray(combine_map_tensor)
                normal_combine_map = img_utils.normalize_anomaly_map_global_gpu(combine_map_gpu)
                t2 = time.perf_counter()
                logger.info(f"[AI][Obj {obj_data.obj_id}] Inference Time  :{(t2 - t1) * 1000:.2f} ms")
                label, bounding_boxes = self.heatmap_processor.process_and_evaluate_image(normal_combine_map)
                t3 = time.perf_counter()
                logger.info(f"[AI][Obj {obj_data.obj_id}] Heatmap Time :{(t3 - t2) * 1000:.2f} ms")

                # log
                inference_time = t3 - t1
                heat_time = t2 - t1
                self.inference_count += 1
                self.total_inference_time += inference_time
                avg_time = self.total_inference_time / self.inference_count
                logger.info(
                    f"Inference #{self.inference_count}: "
                    f"time={inference_time * 1000:.2f}ms, "
                    f"avg={avg_time * 1000:.2f}ms, "
                    f"boxes={len(bounding_boxes)}"
                    f"heat_time={heat_time * 1000:.2f}ms"

                )
                return gray_image_16bit, normal_combine_map, label, bounding_boxes
            except Exception as e:
                logger.error(f"Error in process_heatmap: {e}", exc_info=True)

            finally:
                if self.inference_count % self.cleanup_interval == 0:
                    self._periodic_cleanup()

    def _periodic_cleanup(self):
        """
        Periodic cleanup every N inferences to prevent memory buildup.
        Called automatically from process_heatmap.
        """
        gc.collect()

        if self.is_gpu_ava:
            torch.cuda.empty_cache()

            # Log memory usage
            if torch.cuda.is_available():
                allocated = torch.cuda.memory_allocated() / (1024 ** 3)
                reserved = torch.cuda.memory_reserved() / (1024 ** 3)
                logger.debug(
                    f"Periodic cleanup #{self.inference_count}: "
                    f"allocated={allocated:.2f}GB, reserved={reserved:.2f}GB"
                )

    def get_stats(self) -> dict:
        """Get inference statistics."""
        avg_time = (
            self.total_inference_time / self.inference_count
            if self.inference_count > 0
            else 0
        )

        stats = {
            "inference_count": self.inference_count,
            "total_time_seconds": self.total_inference_time,
            "average_time_ms": avg_time * 1000,
            "throughput_fps": 1.0 / avg_time if avg_time > 0 else 0
        }

        if self.is_gpu_ava and torch.cuda.is_available():
            stats["gpu_memory_allocated_gb"] = torch.cuda.memory_allocated() / (1024 ** 3)
            stats["gpu_memory_reserved_gb"] = torch.cuda.memory_reserved() / (1024 ** 3)

        return stats

    def clear_gpu(self):
        """Deletes models and clears GPU memory."""
        logger.info("Clearing GPU memory...")
        # Delete model references
        try:
            if hasattr(self, "m1"):
                del self.m1
            if hasattr(self, "m2"):
                del self.m2
        except AttributeError:
            logger.error("Models not found or already deleted.")

        # Clear the PyTorch CUDA cache
        if self.is_gpu_ava:
            gc.collect()
            torch.cuda.empty_cache()

            if torch.cuda.is_available():
                allocated = torch.cuda.memory_allocated() / (1024 ** 3)
                logger.info(f"GPU memory after cleanup: {allocated:.2f}GB")

        logger.info("GPU memory cleared.")

    def close(self):
        """Clean up resources."""
        logger.info("Closing FastFlowInferOptimized...")
        self.clear_gpu()
        logger.info(f"Final stats: {self.get_stats()}")

    def __del__(self):
        """Ensure cleanup on deletion."""
        try:
            self.close()
        except:
            pass


class AIThread(threading.Thread):

    def __init__(self,
                 infer_setting: InferSetting,
                 ai_queue: queue.Queue,
                 visual_queue: queue.Queue,
                 heatmap_config: HeatMapConfig):
        super().__init__(daemon=True, name="AIThread")
        self._stop_event = threading.Event()
        self.ai_infer = FastFlowInfer(
            infer_setting,
            heatmap_config
        )
        self.ai_queue = ai_queue
        self.visual_queue = visual_queue

        # Statistics
        self.processed_count = 0
        self.failed_count = 0
        self.dropped_count = 0

    def start(self):
        super().start()

    def run(self):
        logger.info("AI Thread is starting")
        try:
            while not self._stop_event.is_set():
                try:

                    item = self.ai_queue.get(timeout=0.02)
                    obj_data, histogram_16bit = item
                    s_time = time.perf_counter()
                    gray_image_16bit, anomaly_map, label, bounding_boxes = self.ai_infer.process_heatmap(
                        obj_data,
                        histogram_16bit)
                    message = (obj_data, gray_image_16bit, anomaly_map, label, bounding_boxes)
                    try:
                        self.visual_queue.put(message, timeout=0.02)
                        self.processed_count += 1
                    except queue.Full:
                        logger.error("Visualize queue is full")
                        self.dropped_count += 1
                    elapsed = time.perf_counter() - s_time
                    logger.info(
                        f"[AI Inference] "
                        f"obj_id={obj_data.obj_id}, "
                        f"shape={gray_image_16bit.shape}, "
                        f"boxes={len(bounding_boxes)}, "
                        f"time={elapsed * 1000:.2f}ms"
                    )
                except queue.Empty:
                    pass
                except Exception as ex:
                    self.failed_count += 1
                    logger.error(f"Processing error: {ex}", exc_info=True)
        finally:
            # This block will run when the loop terminates, ensuring safe cleanup
            self.ai_infer.close()

            # Log final stats
            logger.info(
                f"AIThreadOptimized stopped. "
                f"Stats: processed={self.processed_count}, "
                f"failed={self.failed_count}, "
                f"dropped={self.dropped_count}"
            )

            logger.info("AI Thread end")

    def stop(self):
        self._stop_event.set()
        logger.info("AI Thread is stopping")
