import threading
import time

import torch

from app.core.loggers import get_app_logger

logger = get_app_logger()


class AdvancedOptimizations:
    """
    Các optimization techniques khác để maintain high performance
    """

    @staticmethod
    def set_gpu_persistent_mode():
        """
        Giữ GPU luôn ở performance mode
        Cần quyền admin trên một số hệ thống
        """
        try:
            import subprocess
            # Trên Linux với nvidia-smi
            subprocess.run(['nvidia-smi', '-pm', '1'], check=True)
            logger.info("[GPU] Persistent mode enabled")
        except Exception as e:
            logger.warning(f"Could not enable GPU persistent mode: {e}")

    @staticmethod
    def set_cuda_optimization_flags():
        """
        Set các CUDA environment variables để optimize performance
        """
        # Enable TF32 for faster matmul on Ampere+ GPUs
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

        # Enable CUDNN benchmark mode
        torch.backends.cudnn.benchmark = True

        # Disable CUDNN deterministic (for speed)
        torch.backends.cudnn.deterministic = False

        logger.info("[CUDA] Optimization flags set")

    @staticmethod
    def create_shared_cuda_stream():
        """
        Tạo shared CUDA stream cho multiple threads
        Giúp better GPU utilization
        """
        if torch.cuda.is_available():
            stream = torch.cuda.Stream()
            return stream
        return None


class GPUWarmupManager:
    """
    Singleton để manage GPU warm-up state across multiple threads
    Đảm bảo GPU được warm up một lần cho tất cả threads
    """
    _instance = None
    _is_warmed_up = False
    _lock = threading.Lock()

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    @classmethod
    def ensure_gpu_warmup(cls, device):
        """
        Warm up GPU nếu chưa được warm up
        Thread-safe
        """
        with cls._lock:
            if not cls._is_warmed_up and device.type == 'cuda':
                logger.info("[GLOBAL_GPU_WARMUP] Warming up GPU for all threads...")
                start = time.time()

                # Comprehensive warm-up
                with torch.no_grad():
                    # Test various operations
                    dummy = torch.randn(1000, 1000, device=device)
                    _ = dummy @ dummy.T
                    _ = torch.bincount(torch.randint(0, 100000, (10000,), device=device))
                    _ = torch.log1p(torch.rand(1000, 1000, device=device))

                    torch.cuda.synchronize()

                elapsed = (time.time() - start) * 1000
                logger.info(f"[GLOBAL_GPU_WARMUP] Complete in {elapsed:.2f}ms")
                cls._is_warmed_up = True
