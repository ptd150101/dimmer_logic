from typing import Optional, Union, Tuple

import cv2
import numpy as np
import torch
from torchvision import transforms

from app.ai.datasets.base import BaseTileDataset
from app.core.constants import INT16_MAX_VALUE, DEFAULT_OVERLAP
from app.utils import img_utils, patch_utils


class TilePatchDataset(BaseTileDataset):
    def __init__(self,
                 data_dir: str,
                 train: bool = False,
                 patch_size: int = 448,
                 image_size: Optional[Union[int, Tuple[int, int]]] = None,
                 overlap: float = DEFAULT_OVERLAP):
        super(TilePatchDataset, self).__init__(data_dir, train, image_size, patch_size, overlap)
        self.patch_size = patch_size
        self.overlap = overlap
        self.use_random_crop = train

        self.transform_func = transforms.Compose([
            transforms.ToTensor(),
        ])

    def __getitem__(self, idx: Union[int, torch.Tensor]) -> torch.Tensor:
        if torch.is_tensor(idx):
            idx = idx.tolist()
        img_path, position, label = super().__getitem__(idx)
        img_tensor = self._load_and_preprocess(img_path, position)

        return img_tensor

    def _load_and_preprocess(self, img_path: str, position: Tuple[int, int]) -> torch.Tensor:

        img_16bit = img_utils.imread_unicode(img_path)
        if img_16bit is None:
            raise Exception(
                f"Critical error: The image has been filtered but is still unreadable at {img_path}."
            )
        height, width = img_16bit.shape[:2]
        if self.global_width < self.patch_size or self.global_height < self.patch_size:
            del img_16bit
            raise Exception(
                f"Critical error: Image size ({height}x{width}) is too small "
                f"compared to patch_size ({self.patch_size}) at {img_path}."
            )

        # Process with optimized pipeline
        img_tensor = self._preprocess_image_ultra_optimized(img_16bit, position)

        # Explicit cleanup
        del img_16bit

        return img_tensor

    def _preprocess_image_ultra_optimized(self, img_16bit: np.ndarray, position: Tuple[int, int]) -> torch.Tensor:
        x, y = position

        # Step 1: Apply normalization IN-PLACE if possible
        img_normalized = img_utils.apply_img_to_window(
            img_16bit,
            (self.global_height, self.global_width)
        )

        if img_normalized is not img_16bit:
            del img_16bit

        padded_img = patch_utils.padding_image(
            img_normalized,
            self.patch_size,
            self.overlap
        )
        del img_normalized

        patch_img = padded_img[y:y + self.patch_size, x:x + self.patch_size]
        patch_img = np.ascontiguousarray(patch_img)

        del padded_img

        patch_float = patch_img.astype(np.float32, copy=False)
        patch_float /= INT16_MAX_VALUE
        del patch_img

        patch_3channel = np.stack([patch_float, patch_float, patch_float], axis=-1)
        del patch_float

        if self.image_size is not None and self.patch_size != self.image_size:
            patch_resized = cv2.resize(
                patch_3channel,
                (self.image_size, self.image_size),
                interpolation=cv2.INTER_CUBIC
            )
            del patch_3channel
            patch_3channel = patch_resized

        img_tensor = self.transform_func(patch_3channel)
        del patch_3channel

        return img_tensor

    def _preprocess_image_optimized(self, img_16bit: np.ndarray, position: Tuple[int, int]) -> torch.Tensor:
        """
        OPTIMIZED VERSION (kept for reference/backward compatibility)
        """
        # Step 1: Normalize to global window size
        normalized_img = img_utils.apply_img_to_window(
            img_16bit,
            (self.global_height, self.global_width)
        )
        if normalized_img is not img_16bit:
            del img_16bit

        # Step 2: Apply padding
        padded_img = patch_utils.padding_image(
            normalized_img,
            self.patch_size,
            self.overlap
        )
        del normalized_img

        # Step 3: Extract patch EARLY
        x, y = position
        patch_img = padded_img[y:y + self.patch_size, x:x + self.patch_size].copy()
        del padded_img

        # Step 4-6: Combined conversion
        patch_processed = self._convert_patch_efficiently(patch_img)
        del patch_img

        # Step 7: Resize if needed
        if self.image_size is not None and self.patch_size != self.image_size:
            patch_processed = cv2.resize(
                patch_processed,
                (self.image_size, self.image_size),
                interpolation=cv2.INTER_CUBIC
            )

        # Convert to tensor
        img_tensor = self.transform_func(patch_processed)
        del patch_processed

        return img_tensor

    def _convert_patch_efficiently(self, patch: np.ndarray) -> np.ndarray:
        """Normalize and convert to 3-channel efficiently"""
        patch_float = patch.astype(np.float32) / INT16_MAX_VALUE
        patch_3channel = np.stack([patch_float, patch_float, patch_float], axis=-1)
        return patch_3channel

    def _preprocess_image(self, img_16bit: np.ndarray, position) -> np.ndarray:
        """LEGACY VERSION - NOT RECOMMENDED"""
        normalized_img = img_utils.apply_img_to_window(
            img_16bit,
            (self.global_height, self.global_width)
        )
        padded_img = patch_utils.padding_image(
            normalized_img,
            self.patch_size,
            self.overlap
        )
        patch_img = self._extract_patch(padded_img, position)
        img_normalized = self._normalize_to_float(patch_img)
        img_3channel = self._convert_to_3channel(img_normalized)

        if self.image_size is not None and self.patch_size != self.image_size:
            img_3channel = self._resize_image(img_3channel, self.image_size)

        return img_3channel

    def _extract_patch(self, img: np.ndarray, position: Tuple[int, int]) -> np.ndarray:
        x, y = position
        return img[y:y + self.patch_size, x:x + self.patch_size]

    def _normalize_to_float(self, img: np.ndarray) -> np.ndarray:
        return img.astype(np.float32) / INT16_MAX_VALUE

    def _convert_to_3channel(self, img: np.ndarray) -> np.ndarray:
        return np.repeat(img[:, :, np.newaxis], 3, axis=2)

    def _resize_image(self, img: np.ndarray, target_size: int) -> np.ndarray:
        return cv2.resize(
            img,
            (target_size, target_size),
            interpolation=cv2.INTER_CUBIC
        )

    @property
    def global_size(self):
        return self.global_height, self.global_width

    @staticmethod
    def process_image(img_16bit: np.ndarray, input_size: int):
        """
        Static method for inference - optimized for memory efficiency
        """
        height, width = img_16bit.shape[:2]

        # Resize if needed
        if height != input_size or width != input_size:
            resized_img = cv2.resize(
                img_16bit,
                (input_size, input_size),
                interpolation=cv2.INTER_CUBIC
            )
        else:
            resized_img = img_16bit

        # Combined normalize + 3-channel conversion (memory efficient)
        img_normalized = resized_img.astype(np.float32)
        img_normalized /= INT16_MAX_VALUE  # In-place operation
        img_3channel = np.stack([img_normalized] * 3, axis=-1)
        del img_normalized

        # Convert to tensor
        transform_func = transforms.Compose([transforms.ToTensor()])
        img_tensor = transform_func(img_3channel)
        del img_3channel

        return img_tensor
