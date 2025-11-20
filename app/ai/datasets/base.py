import gc
import os
from typing import Optional, List, Tuple

import cv2
from PIL import Image
from torch.utils.data import Dataset

from app.core.constants import DEFAULT_OVERLAP
from app.core.loggers import get_app_logger
from app.utils import common, img_utils

IMG_PADDING_SIZE = 10

logger = get_app_logger()


class BaseTileDataset(Dataset):

    def __init__(self,
                 data_file: str,
                 train: bool,
                 image_size: Optional[int] = None,
                 patch_size: Optional[int] = None,
                 overlap: Optional[float] = DEFAULT_OVERLAP):
        super(BaseTileDataset, self).__init__()

        self.image_paths: List[str] = []
        self.labels: List[int] = []
        self.image_dimensions: List[Tuple[int, int]] = []
        self.items: List[Tuple[str, Tuple, int]] = []

        self.image_size = image_size
        self.patch_size = patch_size
        self.overlap = overlap

        self.global_width = 0
        self.global_height = 0
        self.train = train

        # Load and process data
        self._load_data_from_file(data_file)
        self._calculate_patches_positions()  # RENAMED: No longer loads images

    def _load_data_from_file(self, data_file: str):
        if not os.path.exists(data_file):
            raise FileNotFoundError(f'File {data_file} not found')
        max_height = 0
        max_width = 0
        with open(data_file, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    img_path, label = self._parse_line(line)
                    if not self._should_include_image(label):
                        continue

                    dimensions = self._get_image_dimensions(img_path)
                    if dimensions is None:
                        continue

                    height, width = dimensions
                    max_height = max(max_height, height)
                    max_width = max(max_width, width)

                    self.image_paths.append(img_path)
                    self.labels.append(label)
                    self.image_dimensions.append((height, width))  # NEW: Store dimensions
                except (ValueError, IndexError) as e:
                    logger.warning(
                        f"Skipping invalid line in {data_file}: {line}. "
                        f"Error: {e}"
                    )
                    continue

        self.global_width = max_width + IMG_PADDING_SIZE
        self.global_height = max_height + IMG_PADDING_SIZE

        gc.collect()

    def _parse_line(self, line: str) -> Tuple[str, int]:
        parts = line.split('|')
        if len(parts) != 2:
            raise ValueError(f"Expected format 'path|label', got: {line}")

        image_path = parts[0].strip()
        label = int(parts[1].strip())

        return image_path, label

    def _should_include_image(self, label: int) -> bool:
        """
        Determine if an image should be included based on label and mode.

        Args:
            label: Image label

        Returns:
            True if image should be included, False otherwise
        """
        if self.train:
            return label == 0
        return True

    def _get_image_dimensions(self, image_path: str) -> Optional[Tuple[int, int]]:
        """Get image dimensions WITHOUT loading the full image into memory."""
        if not common.is_file_exists(image_path):
            logger.warning(f"Image file not found: {image_path}")
            return None

        try:
            try:
                with Image.open(image_path) as img:
                    width, height = img.size
                    return (height, width)
            except Exception:
                pass

            img = cv2.imread(image_path, cv2.IMREAD_UNCHANGED)
            if img is None:
                # Fallback to unicode reader
                img = img_utils.imread_unicode(image_path, cv2.IMREAD_UNCHANGED)
                if img is None:
                    logger.warning(f"Failed to read image: {image_path}")
                    return None

            dimensions = img.shape[:2]
            del img
            gc.collect()

            return dimensions

        except Exception as e:
            logger.error(f"Error reading image {image_path}: {e}")
            return None

    def _calculate_patches_positions(self):
        for idx, (img_path, label) in enumerate(zip(self.image_paths, self.labels)):
            try:
                # Get original dimensions (already stored)
                orig_height, orig_width = self.image_dimensions[idx]

                # Calculate scaled dimensions to global window
                scaled_height, scaled_width = self._calculate_scaled_dimensions(
                    orig_height, orig_width
                )

                # Calculate patch positions based on scaled dimensions
                patch_positions = self._calculate_positions_for_dimensions(
                    scaled_height, scaled_width
                )

                for position in patch_positions:
                    self.items.append((img_path, position, label))

            except Exception as e:
                logger.error(f"Error calculating patches for {img_path}: {e}")
                continue
        gc.collect()

    def _calculate_scaled_dimensions(self, height: int, width: int) -> Tuple[int, int]:
        """Calculate dimensions after scaling to global window."""
        # This replicates the logic in img_utils.apply_img_to_window
        # but without loading the image
        if height == self.global_height and width == self.global_width:
            return height, width
        return self.global_height, self.global_width

    def _calculate_positions_for_dimensions(self, height: int, width: int) -> List[Tuple[int, int]]:
        """
        Calculate patch positions for given dimensions.
        This replicates patch_utils.extract_patche_position but without the image.
        """
        # Apply padding calculation
        stride = int(self.patch_size * (1 - self.overlap))
        pad_h = (stride - (height - self.patch_size) % stride) % stride
        pad_w = (stride - (width - self.patch_size) % stride) % stride

        padded_h = height + pad_h
        padded_w = width + pad_w

        # Calculate positions
        positions = []
        for y in range(0, padded_h - self.patch_size + 1, stride):
            for x in range(0, padded_w - self.patch_size + 1, stride):
                positions.append((x, y))

        return positions

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx: int) -> Tuple[str, Tuple[int, int], int]:
        """Returns (image_path, position, label) - image is NOT loaded here."""
        return self.items[idx]
