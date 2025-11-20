import cupy as cp
import torch

from app.core.loggers import get_app_logger

logger = get_app_logger()


class GPUMemoryManager:
    """Context manager để đảm bảo GPU memory được cleanup đúng cách"""

    def __init__(self):
        self.mempool = cp.get_default_memory_pool()
        self.pinned_mempool = cp.get_default_pinned_memory_pool()
        self.initial_memory = None

    def __enter__(self):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        self.initial_memory = self.mempool.used_bytes()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        # Force garbage collection
        import gc
        gc.collect()

        # Free CuPy memory pools
        self.mempool.free_all_blocks()
        self.pinned_mempool.free_all_blocks()

        # Clear PyTorch cache
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.synchronize()

        # Log memory usage
        final_memory = self.mempool.used_bytes()
        logger.debug(f"Memory freed: {(self.initial_memory - final_memory) / 1024 ** 2:.2f} MB")


class NoOpGPUMemoryManager:

    def __init__(self):
        pass

    def __enter__(self):
        logger.debug("NoOpGPUMemoryManager: entering (doing nothing)")
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        logger.debug("NoOpGPUMemoryManager: exiting (doing nothing)")
