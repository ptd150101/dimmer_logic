from functools import lru_cache
from threading import Lock
from typing import Dict, Tuple, Optional
import hashlib

from app.core.loggers import get_app_logger

logger = get_app_logger()


class ModelCache:
    """
    Thread-safe model cache với LRU eviction
    Singleton pattern để share across instances
    """

    _instance = None
    _lock = Lock()

    def __new__(cls):
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
                    cls._instance._cache = {}
                    cls._instance._cache_lock = Lock()
                    cls._instance._stats = {
                        "hits": 0,
                        "misses": 0,
                        "evictions": 0
                    }
        return cls._instance

    def _get_cache_key(self, weight_path: str) -> str:
        """Generate cache key từ weight path và file hash"""
        # Use file hash để detect weight changes
        with open(weight_path, 'rb') as f:
            # Read only first 1MB for speed
            file_hash = hashlib.md5(f.read(1024 * 1024)).hexdigest()
        return f"{weight_path}:{file_hash}"

    def get(self, weight_path: str) -> Optional[Tuple]:
        """Get model from cache"""
        cache_key = self._get_cache_key(weight_path)

        with self._cache_lock:
            if cache_key in self._cache:
                self._stats["hits"] += 1
                logger.debug(f"✅ Model cache HIT for {weight_path}")
                return self._cache[cache_key]
            else:
                self._stats["misses"] += 1
                logger.debug(f"❌ Model cache MISS for {weight_path}")
                return None

    def put(self, weight_path: str, model_data: Tuple, max_cache_size: int = 3):
        """
        Put model into cache với LRU eviction
        max_cache_size: maximum number of models to cache
        """
        cache_key = self._get_cache_key(weight_path)

        with self._cache_lock:
            # LRU eviction nếu cache full
            if len(self._cache) >= max_cache_size and cache_key not in self._cache:
                # Evict oldest entry (simple FIFO for now, can improve to true LRU)
                oldest_key = next(iter(self._cache))
                del self._cache[oldest_key]
                self._stats["evictions"] += 1
                logger.info(f"🗑️  Evicted model from cache: {oldest_key}")

            self._cache[cache_key] = model_data
            logger.info(f"💾 Cached model: {weight_path}")

    def clear(self):
        """Clear all cached models"""
        with self._cache_lock:
            self._cache.clear()
            logger.info("🗑️  Cleared model cache")

    def get_stats(self) -> dict:
        """Get cache statistics"""
        with self._cache_lock:
            total_requests = self._stats["hits"] + self._stats["misses"]
            hit_rate = self._stats["hits"] / total_requests if total_requests > 0 else 0

            return {
                **self._stats,
                "cache_size": len(self._cache),
                "hit_rate": f"{hit_rate:.2%}"
            }
