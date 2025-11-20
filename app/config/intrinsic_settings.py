from typing import Dict, Any

import cv2
import numpy as np

from app.config.base import BaseSettings


class IntrinsicSettings(BaseSettings):

    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self.new_camera_mtx = None
        self.roi = None

    @property
    def camera_matrix(self) -> np.array:
        rows = self.settings['camera_matrix']['rows']
        cols = self.settings['camera_matrix']['cols']
        data = self.settings['camera_matrix']['data']
        matrix = np.array(data).reshape(rows, cols)
        return matrix

    @property
    def distortion_coefficients(self):
        rows = self.settings['distortion_coefficients']['rows']
        cols = self.settings['distortion_coefficients']['cols']
        data = self.settings['distortion_coefficients']['data']
        matrix = np.array(data).reshape(rows, cols)
        return matrix

    @property
    def r_vecs(self):
        rows = self.settings['rvecs']['rows']
        cols = self.settings['rvecs']['cols']
        data = self.settings['rvecs']['data']
        matrix = np.array(data).reshape(rows, cols)
        return matrix

    @property
    def t_vecs(self):
        rows = self.settings['tvecs']['rows']
        cols = self.settings['tvecs']['cols']
        data = self.settings['tvecs']['data']
        matrix = np.array(data).reshape(rows, cols)
        return matrix

    def calculate_optimal_camera_matrix(self, image_size: tuple, alpha: int = 0):
        new_camera_mtx, roi = cv2.getOptimalNewCameraMatrix(
            self.camera_matrix,
            self.distortion_coefficients,
            image_size,
            alpha,
            image_size)
        self.new_camera_mtx = new_camera_mtx
        self.roi = roi
        return new_camera_mtx, roi

    def process_calibration_image(self, image):
        dst = cv2.undistort(image, self.camera_matrix, self.distortion_coefficients, None, self.new_camera_mtx)
        x, y, w, h = self.roi
        dst = dst[y:y + h, x:x + w]
        return dst
