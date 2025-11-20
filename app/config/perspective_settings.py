from typing import Dict, Any, Tuple, Optional

import cv2
import numpy as np

from .base import BaseSettings


class PerspectiveSettings(BaseSettings):

    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)

    @property
    def dst_points(self):
        dest_points = self.settings['destination']
        tl = dest_points['tl']
        tr = dest_points['tr']
        br = dest_points['br']
        bl = dest_points['bl']
        dst = np.array([tl, tr, br, bl], dtype=np.float32)
        return dst

    @property
    def src_points(self):
        src_p = self.settings['source']
        tl = src_p['tl']
        tr = src_p['tr']
        br = src_p['br']
        bl = src_p['bl']
        src = np.array([tl, tr, br, bl], dtype=np.float32)
        return src

    @property
    def wrap_size(self) -> Tuple[int, int]:
        width = self.settings['wrap_size']['width']
        height = self.settings['wrap_size']['height']
        return width, height

    @property
    def matrix_perspective(self):
        src = self.src_points
        dst = self.dst_points
        matrix = cv2.getPerspectiveTransform(src, dst)
        return matrix

    def process_perspective(self, image: np.ndarray):
        matrix = self.matrix_perspective
        width, height = self.wrap_size
        dst = cv2.warpPerspective(image, matrix, (width, height))
        return dst

    def calculate_pov_duration_us(self, time_us_per_pixel: float, pov_height: Optional[int] = None):
        ori_width, ori_height = self.wrap_size
        if pov_height is None:
            pov_height = ori_height
        return pov_height * time_us_per_pixel
