import math
import queue
import threading
import time
import traceback
from datetime import datetime
from typing import Optional, Tuple, List, Set

import cupy as cp
import cv2
import numpy as np

from app.ai.pipelines.io_processor import AsyncIOHandler
from app.core.constants import DEFAULT_EXPORT_HEATMAP_DIR, COLOR_TEXT, RATIO_BORDER_W, RATIO_BORDER_H, COLOR_NG, \
    COLOR_OK, OVER_LAY
from app.core.datatypes import IOTask, VisualConfig
from app.core.enums import Screen, DefectType
from app.core.loggers import get_app_logger
from app.pipe.client import NamedPipeClient
from app.utils import img_utils

logger = get_app_logger()


class VisualizeWithoutGrid:

    def __init__(self, config: VisualConfig):
        self.config = config

    def visualize_heatmap(self,
                          his_8bit_img,
                          obj_id):
        ori_h,ori_w= his_8bit_img.shape[:2]
        thickness = img_utils.calculate_required_thickness(
            ori_w,
            ori_h,
            self.config.show_his_width,
            self.config.show_his_height,
        )
        resize_his_img = cv2.resize(his_8bit_img, (self.config.show_his_width, self.config.show_his_height),
                                    cv2.INTER_NEAREST)
        his_img_color = cv2.applyColorMap(resize_his_img, cv2.COLORMAP_JET)
        cv2.putText(his_img_color, f"Object {obj_id}", (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 1,
                    (255, 255, 255),
                    thickness)
        return his_img_color

    def visualize_detection(self,
                            his_8bit_img,
                            anomaly_map,
                            bounding_boxes,
                            obj_id,
                            label):
        ori_h, ori_w = his_8bit_img.shape[:2]
        img_rgb = cv2.cvtColor(his_8bit_img, cv2.COLOR_GRAY2BGR)
        heatmap = cv2.applyColorMap(anomaly_map, cv2.COLORMAP_JET)
        invert_img_rgb = 255 - img_rgb
        overlay_img = cv2.addWeighted(invert_img_rgb, 0.7, heatmap, 0.3, 0)

        bbox_color = (0, 0, 255)
        img_utils.draw_bounding_boxes(overlay_img, bounding_boxes, bbox_color)
        resize_img = cv2.resize(overlay_img,
                                (self.config.show_his_width, self.config.show_his_height),
                                cv2.INTER_NEAREST)
        label_text = f"Object {obj_id}: NG" if label else f"Object {obj_id}: OK"
        label_color = (0, 0, 255) if label else (0, 255, 0)
        cv2.putText(overlay_img, label_text, (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, label_color, 1)
        cv2.putText(resize_img, label_text, (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, label_color, 1)
        return overlay_img, resize_img


class ROITileVisualizer:

    def __init__(self, config):
        """
        Args:
            config: VisualConfig object chứa các thông số cấu hình
        """
        self.config = config
        self.image_master_path = config.master_img_path
        self.roi_master = self.split_roi_coord(config.maser_roi)
        self.roi_grid = self.split_ratio(config.ratio_grid)
        self.color_tile = config.color_tile
        self.color_box = config.color_box
        self.thickness_tile = config.thickness_tile
        self.thickness_box = config.thickness_box

        # Computed properties
        self.img_master = None
        self.cell_w = None
        self.cell_h = None
        self.R = None  # Number of rows
        self.C = None  # Number of columns

        # Load và prepare
        self.load_images()
        self.prepare_roi()

    def load_images(self) -> None:
        """Load master image từ file"""
        self.img_master = img_utils.read_gray_image(self.image_master_path, flag=True)



        if self.img_master is None:
            raise FileNotFoundError(f"Error: Cannot read image from path: {self.image_master_path}")
        ori_h, ori_w = self.img_master.shape[:2]
        self.thickness_tile =img_utils.calculate_required_thickness(
            ori_w,
            ori_h,
            self.config.show_his_width,
            self.config.show_his_height,
        )

    def prepare_roi(self) -> None:
        """Chuẩn bị các thông số grid dựa trên ROI và ratio_grid"""
        if self.roi_master is None:
            return

        x1, y1, x2, y2 = self.roi_master
        roi_w = x2 - x1
        roi_h = y2 - y1

        if self.roi_grid is None:
            return

        self.R, self.C = self.roi_grid
        self.cell_w = roi_w / self.C
        self.cell_h = roi_h / self.R

    def map_bounding_boxes(
            self,
            heatmap_img: np.ndarray,
            bounding_boxes: List[Tuple[int, int, int, int]]
    ) -> List[Tuple[int, int, int, int]]:
        """
        Biến đổi bounding boxes từ tọa độ trên heatmap sang tọa độ ROI trên master image.

        Args:
            heatmap_img: Ảnh heatmap (để lấy kích thước)
            bounding_boxes: List các boxes với format (x1, y1, x2, y2) trên heatmap

        Returns:
            List các boxes đã được map vào tọa độ ROI (relative to ROI origin)
        """
        H_heatmap, W_heatmap = heatmap_img.shape[:2]
        x1_roi, y1_roi, x2_roi, y2_roi = self.roi_master
        roi_w = x2_roi - x1_roi
        roi_h = y2_roi - y1_roi

        # Tính scale factor
        scale_x = roi_w / W_heatmap
        scale_y = roi_h / H_heatmap

        boxes_mapped = []
        MIN_SIZE = 2  # Minimum size cho width và height

        for (x1, y1, x2, y2) in bounding_boxes:
            # Map từ heatmap coordinates sang ROI coordinates
            mapped_x1 = int(x1 * scale_x)
            mapped_y1 = int(y1 * scale_y)
            mapped_x2 = int(x2 * scale_x)
            mapped_y2 = int(y2 * scale_y)

            # Đảm bảo minimum size 2x2 pixels
            box_w = mapped_x2 - mapped_x1
            box_h = mapped_y2 - mapped_y1

            if box_w < MIN_SIZE:
                # Mở rộng box về 2 phía để đạt MIN_SIZE
                center_x = (mapped_x1 + mapped_x2) // 2
                mapped_x1 = center_x - MIN_SIZE // 2
                mapped_x2 = mapped_x1 + MIN_SIZE

            if box_h < MIN_SIZE:
                # Mở rộng box về 2 phía để đạt MIN_SIZE
                center_y = (mapped_y1 + mapped_y2) // 2
                mapped_y1 = center_y - MIN_SIZE // 2
                mapped_y2 = mapped_y1 + MIN_SIZE

            # Clip để không vượt quá ROI boundaries
            mapped_x1 = max(0, min(mapped_x1, roi_w))
            mapped_y1 = max(0, min(mapped_y1, roi_h))
            mapped_x2 = max(0, min(mapped_x2, roi_w))
            mapped_y2 = max(0, min(mapped_y2, roi_h))

            # Chỉ thêm box hợp lệ
            if mapped_x2 > mapped_x1 and mapped_y2 > mapped_y1:
                boxes_mapped.append((mapped_x1, mapped_y1, mapped_x2, mapped_y2))

        return boxes_mapped

    def find_intersecting_tiles(
            self,
            boxes_mapped: List[Tuple[int, int, int, int]]
    ) -> Set[Tuple[int, int]]:
        """
        Tìm các ô grid giao với bất kỳ bounding box nào.

        Args:
            boxes_mapped: List các boxes trong tọa độ ROI

        Returns:
            Set các tuple (row, col) của các ô grid giao với boxes
        """
        if self.roi_grid is None:
            return set()

        intersecting_tiles = set()

        for x1, y1, x2, y2 in boxes_mapped:
            # Clip box trong phạm vi ROI
            x1 = max(0, x1)
            y1 = max(0, y1)
            x2 = min(self.C * self.cell_w, x2)
            y2 = min(self.R * self.cell_h, y2)

            if x2 <= x1 or y2 <= y1:
                continue

            # Tìm các ô grid mà box này giao với
            col_start = int(x1 // self.cell_w)
            col_end = int((x2 - 1) // self.cell_w)  # -1 để handle edge case
            row_start = int(y1 // self.cell_h)
            row_end = int((y2 - 1) // self.cell_h)

            for r in range(row_start, row_end + 1):
                for c in range(col_start, col_end + 1):
                    if 0 <= r < self.R and 0 <= c < self.C:
                        intersecting_tiles.add((r, c))

        return intersecting_tiles

    def draw_boxes_on_master(
            self,
            image: np.ndarray,
            boxes_mapped: List[Tuple[int, int, int, int]]
    ) -> None:
        """
        Vẽ các bounding boxes lên master image.

        Args:
            image: Master image (sẽ được modify in-place)
            boxes_mapped: List các boxes trong tọa độ ROI
        """
        x1_roi, y1_roi, x2_roi, y2_roi = self.roi_master
        red_color = (0, 0, 255)
        for (x1, y1, x2, y2) in boxes_mapped:
            # Convert từ ROI coordinates sang master image coordinates
            x1_master = x1 + x1_roi
            y1_master = y1 + y1_roi
            x2_master = x2 + x1_roi
            y2_master = y2 + y1_roi

            # Clip trong master image boundaries
            x1_master = max(x1_roi, min(x1_master, x2_roi))
            y1_master = max(y1_roi, min(y1_master, y2_roi))
            x2_master = max(x1_roi, min(x2_master, x2_roi))
            y2_master = max(y1_roi, min(y2_master, y2_roi))

            if x1_master >= x2_master or y1_master >= y2_master:
                continue

            # Vẽ rectangle
            cv2.rectangle(
                image,
                (x1_master, y1_master),
                (x2_master, y2_master),
                red_color,
                self.thickness_tile,
                0
            )

    def draw_grid_with_highlights(
            self,
            image: np.ndarray,
            intersecting_tiles: Set[Tuple[int, int]],
            overlay_alpha: float = 0.5
    ) -> None:
        if self.roi_grid is None:
            return

        x1_roi, y1_roi, x2_roi, y2_roi = self.roi_master

        # Tạo overlay để tô màu
        overlay = image.copy()
        yellow_bgr = self.hex_to_bgr(self.color_box) if isinstance(self.color_box, str) else self.color_box

        # Vẽ từng ô grid
        for r in range(self.R):
            for c in range(self.C):
                # Tính tọa độ ô trong master image
                x_min = x1_roi + c * self.cell_w
                y_min = y1_roi + r * self.cell_h
                x_max = x1_roi + (c + 1) * self.cell_w
                y_max = y1_roi + (r + 1) * self.cell_h

                # Clip trong ROI boundaries
                x_min = int(max(x1_roi, min(x_min, x2_roi)))
                y_min = int(max(y1_roi, min(y_min, y2_roi)))
                x_max = int(max(x1_roi, min(x_max, x2_roi)))
                y_max = int(max(y1_roi, min(y_max, y2_roi)))

                # Nếu ô này giao với box, tô màu vàng
                if (r, c) in intersecting_tiles:
                    cv2.rectangle(
                        overlay,
                        (x_min, y_min),
                        (x_max, y_max),
                        yellow_bgr,
                        -1  # Fill
                    )

                # Vẽ viền grid
                cv2.rectangle(
                    image,
                    (x_min, y_min),
                    (x_max, y_max),
                    self.color_tile,
                    self.thickness_tile
                )

        # Blend overlay với image gốc
        cv2.addWeighted(overlay, overlay_alpha, image, 1 - overlay_alpha, 0, image)

    def visualize(
            self,
            heatmap_img: np.ndarray,
            bounding_boxes: List[Tuple[int, int, int, int]]
    ) -> np.ndarray:
        """
        Main function để visualize bounding boxes lên master image.

        Args:
            heatmap_img: Ảnh heatmap chứa bounding boxes
            bounding_boxes: List các boxes (x1, y1, x2, y2) trên heatmap

        Returns:
            Master image với visualization
        """
        # Load fresh master image
        self.load_images()

        boxes = self.get_bounding_boxes(bounding_boxes)

        self.draw_roi_master(self.img_master)

        # Step 1: Map bounding boxes từ heatmap sang ROI coordinates
        boxes_mapped = self.map_bounding_boxes(heatmap_img, boxes)

        # Step 2: Kiểm tra roi_grid
        if self.roi_grid is None:
            # Case 3.1: Không có grid, chỉ vẽ boxes
            self.draw_boxes_on_master(self.img_master, boxes_mapped)
        else:
            # Case 3.2: Có grid
            # 3.2.1: Tìm các ô grid giao với boxes
            intersecting_tiles = self.find_intersecting_tiles(boxes_mapped)

            # 3.2.2: Vẽ grid với các ô được highlight
            self.draw_grid_with_highlights(self.img_master, intersecting_tiles)
            # self.draw_boxes_on_master(self.img_master, boxes_mapped)

        return self.img_master

    def draw_roi_master(self, image: np.ndarray) -> None:
        x1_roi, y1_roi, x2_roi, y2_roi = self.roi_master
        yellow_bgr = self.hex_to_bgr(self.color_box) if isinstance(self.color_box, str) else self.color_box
        cv2.rectangle(image, (x1_roi, y1_roi), (x2_roi, y2_roi), yellow_bgr, self.thickness_tile, 0)

    def get_grid_image(self, heat_img, bounding_boxes: list, show_h: int, show_w: int, type_detect: str):
        image_master = self.visualize(heat_img, bounding_boxes)
        black_image = np.zeros((show_h, show_w, 3), dtype=np.uint8)
        result_image = self.draw_colored_border(black_image, type_detect=type_detect, inner_img=image_master)
        return result_image

    def visualize_heatmap(self,
                          his_8bit_img,
                          anomaly_map,
                          bounding_boxes,
                          obj_id,
                          label):
        img_rgb = cv2.cvtColor(his_8bit_img, cv2.COLOR_GRAY2BGR)
        heatmap = cv2.applyColorMap(anomaly_map, cv2.COLORMAP_JET)
        invert_img_rgb = 255 - img_rgb
        overlay_img = cv2.addWeighted(invert_img_rgb, 0.7, heatmap, 0.3, 0)

        bbox_color = (0, 0, 255)
        img_utils.draw_bounding_boxes(overlay_img, bounding_boxes, bbox_color)
        resize_img = cv2.resize(overlay_img, (self.config.show_his_width, self.config.show_his_height),
                                cv2.INTER_NEAREST)
        label_text = f"Object {obj_id}: NG" if label else f"Object {obj_id}: OK"
        label_color = (0, 0, 255) if label else (0, 255, 0)
        cv2.putText(resize_img, label_text, (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, label_color, 1)
        return resize_img

    # ==================== Utility Methods ====================



    @staticmethod
    def draw_colored_border(image: np.ndarray, color=COLOR_OK, type_detect=None, inner_img=None):
        h, w = image.shape[:2]
        border_w = int(RATIO_BORDER_W * w)
        border_h = int(RATIO_BORDER_H * h)

        img_colored = image.copy()
        if type_detect is not None:
            if str(type_detect).upper() == "NG":
                color = COLOR_NG
                text = "NG"
            elif str(type_detect).upper() == "OK":
                color = COLOR_OK
                text = "OK"
            else:
                text = str(type_detect)
        else:
            text = ""

        img_colored[0:border_h, :] = color
        img_colored[h - border_h:h, :] = color
        img_colored[:, 0:border_w] = color
        img_colored[:, w - border_w:w] = color
        img_colored[border_h:h - border_h, border_w:w - border_w] = color
        if text:
            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = max(0.5, min(w, h) / 500)
            thickness = max(1, int(min(w, h) / 400))
            (text_w, text_h), _ = cv2.getTextSize(text, font, font_scale, thickness)

            text_x = int(border_w / 2 - text_w / 2)
            text_y = border_h * 4

            cv2.putText(
                img_colored,
                text,
                (text_x, text_y),
                font,
                font_scale,
                COLOR_TEXT,
                thickness,
                cv2.LINE_AA
            )
        if inner_img is not None:
            inner_height, inner_width = inner_img.shape[:2]
            available_w = w - 2 * border_w
            available_h = h - 2 * border_h

            scale = min(available_w / inner_width, available_h / inner_height)
            new_w = int(inner_width * scale)
            new_h = int(inner_height * scale)

            inner_resized = cv2.resize(inner_img, (new_w, new_h))

            start_x = border_w + (available_w - new_w) // 2
            start_y = border_h + (available_h - new_h) // 2

            img_colored[start_y:start_y + new_h, start_x:start_x + new_w] = inner_resized

        return img_colored

    @staticmethod
    def get_bounding_boxes(bounding_boxes: list):
        boxes = [
            (box.x_min, box.y_min, box.x_max, box.y_max)
            for box in bounding_boxes
        ]
        return boxes

    @staticmethod
    def hex_to_bgr(hex_color: str) -> Tuple[int, int, int]:
        """Convert hex color string to BGR tuple"""
        hex_color = hex_color.lstrip('#')
        r = int(hex_color[0:2], 16)
        g = int(hex_color[2:4], 16)
        b = int(hex_color[4:6], 16)
        return (b, g, r)

    @staticmethod
    def split_roi_coord(roi_coord_str: str) -> Optional[Tuple[int, int, int, int]]:
        """Parse ROI coordinate string 'x1,y1,x2,y2'"""
        try:
            roi_coord = tuple(map(int, roi_coord_str.split(',')))
            if len(roi_coord) != 4:
                raise ValueError("Invalid roi format: expected 4 values")
            return roi_coord
        except Exception as ex:
            logger.error(f"Error parsing ROI coordinates: {ex}", exc_info=True)
            traceback.print_exc()
            return None

    @staticmethod
    def split_ratio(ratio_str: Optional[str]) -> Optional[Tuple[int, int]]:
        """Parse ratio string 'RxC' (e.g., '10x10')"""
        if not ratio_str:
            return None
        try:
            ratio = tuple(map(int, ratio_str.split('x')))
            if len(ratio) != 2:
                raise ValueError("Invalid ratio format: expected 'RxC'")
            return ratio
        except Exception as ex:
            logger.error(f"Error parsing ratio: {ex}", exc_info=True)
            traceback.print_exc()
            return None


class ROITileVisualizerWithPerspective:

    def __init__(self, config):
        """
        Args:
            config: VisualConfig object chứa các thông số cấu hình
        """
        self.config = config
        self.image_master_path = config.master_img_path
        self.roi_master = self.split_roi_coord(config.maser_roi)
        self.roi_grid = self.split_ratio(config.ratio_grid)
        self.color_tile = config.color_tile
        self.color_box = config.color_box
        self.thickness_tile = config.thickness_tile
        self.thickness_box = config.thickness_box

        # Computed properties
        self.img_master = None
        self.cell_w = None
        self.cell_h = None
        self.R = None
        self.C = None

        # Perspective transformation matrix
        self.perspective_matrix = None
        self.inv_perspective_matrix = None

        self.load_images()
        self.prepare_roi()

    def load_images(self) -> None:
        """Load master image từ file"""
        self.img_master = img_utils.read_gray_image(self.image_master_path, flag=True)

        if self.img_master is None:
            raise FileNotFoundError(f"Error: Cannot read image from path: {self.image_master_path}")

    def prepare_roi(self) -> None:
        """Chuẩn bị các thông số grid dựa trên ROI và ratio_grid"""
        if self.roi_master is None:
            return

        x1, y1, x2, y2 = self.roi_master
        roi_w = x2 - x1
        roi_h = y2 - y1

        if self.roi_grid is None:
            return

        self.R, self.C = self.roi_grid
        self.cell_w = roi_w // self.C
        self.cell_h = roi_h // self.R

    def compute_perspective_matrix(
            self,
            heatmap_shape: Tuple[int, int]
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Tính perspective transformation matrix từ heatmap sang ROI.

        Principle:
        - Heatmap corners (4 points) → ROI corners (4 points)
        - Sử dụng cv2.getPerspectiveTransform để tính matrix 3x3

        Args:
            heatmap_shape: (height, width) của heatmap

        Returns:
            (matrix, inv_matrix): Forward và inverse transformation matrices
        """
        h_heat, w_heat = heatmap_shape
        x1_roi, y1_roi, x2_roi, y2_roi = self.roi_master
        roi_w = x2_roi - x1_roi
        roi_h = y2_roi - y1_roi

        # Define 4 corners của heatmap (source points)
        src_points = np.float32([
            [0, 0],  # Top-left
            [w_heat, 0],  # Top-right
            [w_heat, h_heat],  # Bottom-right
            [0, h_heat]  # Bottom-left
        ])

        # Define 4 corners của ROI trong master coordinate (destination points)
        # Note: ROI coordinates are absolute trong master image
        dst_points = np.float32([
            [x1_roi, y1_roi],  # Top-left
            [x2_roi, y1_roi],  # Top-right
            [x2_roi, y2_roi],  # Bottom-right
            [x1_roi, y2_roi]  # Bottom-left
        ])

        # Compute perspective transformation matrix
        matrix = cv2.getPerspectiveTransform(src_points, dst_points)

        # Compute inverse matrix (useful for reverse mapping if needed)
        inv_matrix = cv2.getPerspectiveTransform(dst_points, src_points)

        return matrix, inv_matrix

    def transform_point_perspective(
            self,
            point: Tuple[float, float],
            matrix: np.ndarray
    ) -> Tuple[float, float]:
        """
        Transform một điểm sử dụng perspective matrix.

        Math:
        [x']   [m00 m01 m02]   [x]
        [y'] = [m10 m11 m12] × [y]
        [w']   [m20 m21 m22]   [1]

        Final: x_new = x'/w', y_new = y'/w'

        Args:
            point: (x, y) coordinate
            matrix: 3x3 perspective transformation matrix

        Returns:
            (x_new, y_new) transformed coordinate
        """
        x, y = point

        # Homogeneous coordinates
        point_homo = np.array([x, y, 1.0])

        # Apply transformation
        transformed = matrix @ point_homo

        # Convert back from homogeneous (divide by w)
        w = transformed[2]
        if w != 0:
            x_new = transformed[0] / w
            y_new = transformed[1] / w
        else:
            # Fallback nếu w = 0 (shouldn't happen with valid matrix)
            x_new, y_new = x, y
            logger.warning(f"Division by zero in perspective transform for point {point}")

        return (x_new, y_new)

    def transform_box_perspective(
            self,
            box: Tuple[int, int, int, int],
            matrix: np.ndarray
    ) -> Tuple[int, int, int, int]:
        """
        Transform một bounding box sử dụng perspective matrix.

        Strategy:
        - Transform 4 corners của box
        - Tìm bounding rectangle của 4 corners đã transform
        - Đảm bảo minimum size

        Args:
            box: (x1, y1, x2, y2) trong heatmap coordinates
            matrix: Perspective transformation matrix

        Returns:
            (x1_new, y1_new, x2_new, y2_new) trong master coordinates
        """
        x1, y1, x2, y2 = box

        # Transform 4 corners
        corners = [
            (x1, y1),  # Top-left
            (x2, y1),  # Top-right
            (x2, y2),  # Bottom-right
            (x1, y2)  # Bottom-left
        ]

        transformed_corners = [
            self.transform_point_perspective(corner, matrix)
            for corner in corners
        ]

        # Extract x và y coordinates
        xs = [c[0] for c in transformed_corners]
        ys = [c[1] for c in transformed_corners]

        # Bounding rectangle
        x1_new = min(xs)
        y1_new = min(ys)
        x2_new = max(xs)
        y2_new = max(ys)

        # Convert to integers
        x1_new = int(np.round(x1_new))
        y1_new = int(np.round(y1_new))
        x2_new = int(np.round(x2_new))
        y2_new = int(np.round(y2_new))

        return (x1_new, y1_new, x2_new, y2_new)

    def map_bounding_boxes_perspective(
            self,
            heatmap_img: np.ndarray,
            bounding_boxes: List[Tuple[int, int, int, int]]
    ) -> List[Tuple[int, int, int, int]]:
        """
        Map bounding boxes từ heatmap sang master image coordinates
        sử dụng perspective transformation.

        Args:
            heatmap_img: Ảnh heatmap
            bounding_boxes: List các boxes (x1, y1, x2, y2) trên heatmap

        Returns:
            List các boxes trong master image coordinates (absolute)
        """
        h_heat, w_heat = heatmap_img.shape[:2]
        x1_roi, y1_roi, x2_roi, y2_roi = self.roi_master

        # Compute perspective matrix
        matrix, inv_matrix = self.compute_perspective_matrix((h_heat, w_heat))
        self.perspective_matrix = matrix
        self.inv_perspective_matrix = inv_matrix

        boxes_mapped = []
        MIN_SIZE = 2  # Minimum size cho width và height

        for box in bounding_boxes:
            # Transform box using perspective
            x1_new, y1_new, x2_new, y2_new = self.transform_box_perspective(box, matrix)

            # Đảm bảo minimum size
            box_w = x2_new - x1_new
            box_h = y2_new - y1_new

            if box_w < MIN_SIZE:
                center_x = (x1_new + x2_new) // 2
                x1_new = center_x - MIN_SIZE // 2
                x2_new = x1_new + MIN_SIZE

            if box_h < MIN_SIZE:
                center_y = (y1_new + y2_new) // 2
                y1_new = center_y - MIN_SIZE // 2
                y2_new = y1_new + MIN_SIZE

            # Clip trong master image boundaries
            x1_new = max(x1_roi, min(x1_new, x2_roi))
            y1_new = max(y1_roi, min(y1_new, y2_roi))
            x2_new = max(x1_roi, min(x2_new, x2_roi))
            y2_new = max(y1_roi, min(y2_new, y2_roi))

            # Only add valid boxes
            if x2_new > x1_new and y2_new > y1_new:
                boxes_mapped.append((x1_new, y1_new, x2_new, y2_new))

        return boxes_mapped

    def boxes_to_roi_relative(
            self,
            boxes_master: List[Tuple[int, int, int, int]]
    ) -> List[Tuple[int, int, int, int]]:
        """
        Convert boxes từ master absolute coordinates sang ROI-relative coordinates.

        Cần thiết cho find_intersecting_tiles().

        Args:
            boxes_master: Boxes in master absolute coordinates

        Returns:
            Boxes in ROI-relative coordinates (origin at ROI top-left)
        """
        x1_roi, y1_roi, _, _ = self.roi_master

        boxes_relative = []
        for (x1, y1, x2, y2) in boxes_master:
            boxes_relative.append((
                x1 - x1_roi,
                y1 - y1_roi,
                x2 - x1_roi,
                y2 - y1_roi
            ))

        return boxes_relative

    def find_intersecting_tiles(
            self,
            boxes_roi_relative: List[Tuple[int, int, int, int]]
    ) -> Set[Tuple[int, int]]:
        """
        Tìm các ô grid giao với bounding boxes.

        Args:
            boxes_roi_relative: Boxes in ROI-relative coordinates

        Returns:
            Set các (row, col) của tiles giao với boxes
        """
        if self.roi_grid is None:
            return set()

        x1_roi, y1_roi, x2_roi, y2_roi = self.roi_master
        roi_w = x2_roi - x1_roi
        roi_h = y2_roi - y1_roi

        intersecting_tiles = set()

        for x1, y1, x2, y2 in boxes_roi_relative:
            # Clip trong ROI bounds
            x1 = max(0, x1)
            y1 = max(0, y1)
            x2 = min(roi_w, x2)
            y2 = min(roi_h, y2)

            if x2 <= x1 or y2 <= y1:
                continue

            # Tìm grid cells
            col_start = int(x1 // self.cell_w)
            col_end = int((x2 - 1) // self.cell_w)
            row_start = int(y1 // self.cell_h)
            row_end = int((y2 - 1) // self.cell_h)

            for r in range(row_start, row_end + 1):
                for c in range(col_start, col_end + 1):
                    if 0 <= r < self.R and 0 <= c < self.C:
                        intersecting_tiles.add((r, c))

        return intersecting_tiles

    def draw_boxes_on_master(
            self,
            image: np.ndarray,
            boxes_master: List[Tuple[int, int, int, int]]
    ) -> None:
        """
        Vẽ bounding boxes lên master image.

        Args:
            image: Master image (modified in-place)
            boxes_master: Boxes in master absolute coordinates
        """
        x1_roi, y1_roi, x2_roi, y2_roi = self.roi_master
        red_color = (0, 0, 255)
        for (x1, y1, x2, y2) in boxes_master:
            # Boxes already in master coordinates, just clip
            x1 = max(x1_roi, min(x1, x2_roi))
            y1 = max(y1_roi, min(y1, y2_roi))
            x2 = max(x1_roi, min(x2, x2_roi))
            y2 = max(y1_roi, min(y2, y2_roi))

            if x1 >= x2 or y1 >= y2:
                continue

            cv2.rectangle(image, (x1, y1), (x2, y2), red_color, self.thickness_box)

    def draw_grid_with_highlights(
            self,
            image: np.ndarray,
            intersecting_tiles: Set[Tuple[int, int]],
            overlay_alpha: float = 0.1
    ) -> None:
        """
        Vẽ grid và highlight các ô giao với boxes.

        Args:
            image: Master image (modified in-place)
            intersecting_tiles: Set of (row, col) to highlight
            overlay_alpha: Transparency for highlights
        """
        if self.roi_grid is None:
            return

        x1_roi, y1_roi, x2_roi, y2_roi = self.roi_master

        overlay = self.img_master.copy()
        yellow_bgr = self.hex_to_bgr(self.color_box) if isinstance(self.color_box, str) else self.color_box

        for r in range(self.R):
            for c in range(self.C):
                x_min = x1_roi + c * self.cell_w
                y_min = y1_roi + r * self.cell_h
                x_max = x1_roi + (c + 1) * self.cell_w
                y_max = y1_roi + (r + 1) * self.cell_h

                x_min = max(x1_roi, min(x_min, x2_roi))
                y_min = max(y1_roi, min(y_min, y2_roi))
                x_max = max(x1_roi, min(x_max, x2_roi))
                y_max = max(y1_roi, min(y_max, y2_roi))

                if (r, c) in intersecting_tiles:
                    cv2.rectangle(overlay, (x_min, y_min), (x_max, y_max), yellow_bgr, -1)

                cv2.rectangle(image, (x_min, y_min), (x_max, y_max), self.color_tile, self.thickness_tile, 0)

        cv2.addWeighted(overlay, OVER_LAY[0], image, OVER_LAY[1], 0, image)

    def draw_roi_master(self, image: np.ndarray) -> None:
        x1_roi, y1_roi, x2_roi, y2_roi = self.roi_master
        yellow_bgr = self.hex_to_bgr(self.color_box) if isinstance(self.color_box, str) else self.color_box
        cv2.rectangle(image, (x1_roi, y1_roi), (x2_roi, y2_roi), yellow_bgr, self.thickness_tile, 0)

    def visualize(
            self,
            heatmap_img: np.ndarray,
            bounding_boxes: List[Tuple[int, int, int, int]],
    ) -> np.ndarray:
        """
        Main visualization function với perspective transformation.

        Args:
            heatmap_img: Ảnh heatmap
            bounding_boxes: Boxes (x1, y1, x2, y2) trên heatmap
            roi_grid: Override roi_grid config

        Returns:
            Master image với visualization
        """
        self.load_images()
        boxes = self.get_bounding_boxes(bounding_boxes)
        # Step 1: Map boxes using perspective transformation
        boxes_master = self.map_bounding_boxes_perspective(heatmap_img, boxes)

        self.draw_roi_master(self.img_master)

        # Step 2: Check grid mode
        if self.roi_grid is None:
            # No grid: just draw boxes
            self.draw_boxes_on_master(self.img_master, boxes_master)
        else:
            # With grid
            boxes_roi_relative = self.boxes_to_roi_relative(boxes_master)
            intersecting_tiles = self.find_intersecting_tiles(boxes_roi_relative)
            self.draw_grid_with_highlights(self.img_master, intersecting_tiles)

        return self.img_master

    def get_grid_image(self, heat_img, bounding_boxes: list, show_h: int, show_w: int, type_detect: str):
        image_master = self.visualize(heat_img, bounding_boxes)
        black_image = np.zeros((show_h, show_w, 3), dtype=np.uint8)
        result_image = self.draw_colored_border(black_image, type_detect=type_detect, inner_img=image_master)
        return result_image

    def visualize_heatmap(self,
                          his_8bit_img,
                          anomaly_map,
                          bounding_boxes,
                          obj_id,
                          label):
        img_rgb = cv2.cvtColor(his_8bit_img, cv2.COLOR_GRAY2BGR)
        heatmap = cv2.applyColorMap(anomaly_map, cv2.COLORMAP_JET)
        invert_img_rgb = 255 - img_rgb
        overlay_img = cv2.addWeighted(invert_img_rgb, 0.7, heatmap, 0.3, 0)

        bbox_color = (0, 0, 255)
        thickness = 1
        img_utils.draw_bounding_boxes(overlay_img, bounding_boxes, bbox_color)
        resize_img = cv2.resize(overlay_img, (self.config.show_his_width, self.config.show_his_height),
                                cv2.INTER_NEAREST)
        label_text = f"Object {obj_id}: NG" if label else f"Object {obj_id}: OK"
        label_color = (0, 0, 255) if label else (0, 255, 0)
        cv2.putText(resize_img, label_text, (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, label_color, thickness)
        return resize_img

    # ==================== Utility Methods ====================

    @staticmethod
    def draw_colored_border(image: np.ndarray, color=COLOR_OK, type_detect=None, inner_img=None):
        h, w = image.shape[:2]
        border_w = int(RATIO_BORDER_W * w)
        border_h = int(RATIO_BORDER_H * h)

        img_colored = image.copy()
        if type_detect is not None:
            if str(type_detect).upper() == "NG":
                color = COLOR_NG
                text = "NG"
            elif str(type_detect).upper() == "OK":
                color = COLOR_OK
                text = "OK"
            else:
                text = str(type_detect)
        else:
            text = ""

        img_colored[0:border_h, :] = color
        img_colored[h - border_h:h, :] = color
        img_colored[:, 0:border_w] = color
        img_colored[:, w - border_w:w] = color
        img_colored[border_h:h - border_h, border_w:w - border_w] = color
        if text:
            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = max(0.5, min(w, h) / 500)
            thickness = max(1, int(min(w, h) / 400))
            (text_w, text_h), _ = cv2.getTextSize(text, font, font_scale, thickness)

            text_x = int(border_w / 2 - text_w / 2)
            text_y = border_h * 4

            cv2.putText(
                img_colored,
                text,
                (text_x, text_y),
                font,
                font_scale,
                COLOR_TEXT,
                thickness,
                cv2.LINE_AA
            )
        if inner_img is not None:
            inner_height, inner_width = inner_img.shape[:2]
            available_w = w - 2 * border_w
            available_h = h - 2 * border_h

            scale = min(available_w / inner_width, available_h / inner_height)
            new_w = int(inner_width * scale)
            new_h = int(inner_height * scale)

            inner_resized = cv2.resize(inner_img, (new_w, new_h))

            start_x = border_w + (available_w - new_w) // 2
            start_y = border_h + (available_h - new_h) // 2

            img_colored[start_y:start_y + new_h, start_x:start_x + new_w] = inner_resized

        return img_colored

    @staticmethod
    def get_bounding_boxes(bounding_boxes: list):
        boxes = [
            (box.x_min, box.y_min, box.x_max, box.y_max)
            for box in bounding_boxes
        ]
        return boxes

    @staticmethod
    def hex_to_bgr(hex_color: str) -> Tuple[int, int, int]:
        """Convert hex color to BGR tuple"""
        hex_color = hex_color.lstrip('#')
        r = int(hex_color[0:2], 16)
        g = int(hex_color[2:4], 16)
        b = int(hex_color[4:6], 16)
        return (b, g, r)

    @staticmethod
    def split_roi_coord(roi_coord_str: str) -> Optional[Tuple[int, int, int, int]]:
        """Parse ROI coordinate string"""
        try:
            roi_coord = tuple(map(int, roi_coord_str.split(',')))
            if len(roi_coord) != 4:
                raise ValueError("Invalid roi format")
            return roi_coord
        except Exception as ex:
            logger.error(f"Error parsing ROI: {ex}", exc_info=True)
            traceback.print_exc()
            return None

    @staticmethod
    def split_ratio(ratio_str: Optional[str]) -> Optional[Tuple[int, int]]:
        """Parse ratio string 'RxC'"""
        if not ratio_str:
            return None
        try:
            ratio = tuple(map(int, ratio_str.split('x')))
            if len(ratio) != 2:
                raise ValueError("Invalid ratio format")
            return ratio
        except Exception as ex:
            logger.error(f"Error parsing ratio: {ex}", exc_info=True)
            traceback.print_exc()
            return None


class VisualizeThread(threading.Thread):

    def __init__(self,
                 config: VisualConfig,
                 visual_queue: queue.Queue,
                 heat_display_queue: queue.Queue,
                 his_display_queue: queue.Queue,
                 export_dir: Optional[str] = DEFAULT_EXPORT_HEATMAP_DIR,
                 client: Optional[NamedPipeClient] = None,
                 io_handler: Optional[AsyncIOHandler] = None):
        super().__init__(daemon=True, name="Visualize")
        if export_dir is None:
            export_dir = DEFAULT_EXPORT_HEATMAP_DIR
        self.config = config
        self.use_grid = config.use_grid
        if self.use_grid:
            self.grid_visualizer = ROITileVisualizer(config)
        else:
            self.visualizer = VisualizeWithoutGrid(config)
        self.visual_queue = visual_queue
        self.heat_display_queue = heat_display_queue
        self.his_display_queue = his_display_queue

        # io
        self.io_handler = io_handler
        self.client = client
        self.export_dir = export_dir
        # Event
        self._stop_event = threading.Event()

    def run(self):
        while not self._stop_event.is_set():
            try:
                item = self.visual_queue.get(timeout=0.03)
                s_time = time.time()
                obj_data, histogram_16bit, anomaly_map, label, bounding_boxes = item
                histogram_16bit_numpy = cp.asnumpy(histogram_16bit)
                anomaly_map_numpy = cp.asnumpy(anomaly_map)
                his_8bit_img = (histogram_16bit_numpy / 256).astype(np.uint8)
                if self.use_grid:
                    type_detect = 'OK' if label == DefectType.OK else 'NG'
                    heat_map = self.grid_visualizer.visualize_heatmap(his_8bit_img,
                                                                      anomaly_map_numpy,
                                                                      bounding_boxes,
                                                                      obj_data.obj_id,
                                                                      label)
                    detect_result = self.grid_visualizer.get_grid_image(
                        his_8bit_img,
                        bounding_boxes,
                        self.config.show_his_height,
                        self.config.show_his_width,
                        type_detect)
                    display_detect_result = detect_result.copy()

                else:
                    heat_map = self.visualizer.visualize_heatmap(
                        his_8bit_img,
                        obj_data.obj_id
                    )
                    detect_result, display_detect_result = self.visualizer.visualize_detection(
                        his_8bit_img,
                        anomaly_map_numpy,
                        bounding_boxes,
                        obj_data.obj_id,
                        label)

                thumbnail_img = img_utils.resize_image_histogram(detect_result, detect_result.shape[0],
                                                                 detect_result.shape[1])

                self._send_his_display_queue(heat_map)
                self._send_heat_display_queue(display_detect_result)
                self._schedule_io_task(
                    obj_data.obj_id,
                    histogram_16bit_numpy,
                    detect_result,
                    thumbnail_img,
                    label
                )
                e_time = time.time()
                logger.info(
                    f"[Visual] Visual object {obj_data.obj_id} have {len(bounding_boxes)} boxes can exe time:{(e_time - s_time) * 1000} ms at {e_time}")

            except queue.Empty:
                pass

    def _send_heat_display_queue(self, result_img):
        try:
            self.heat_display_queue.put_nowait(result_img)
        except Exception as ex:
            logger.error(ex, exc_info=True)

    def _send_his_display_queue(self, result_img):
        try:
            self.his_display_queue.put_nowait(result_img)
        except Exception as ex:
            logger.error(ex, exc_info=True)

    def _schedule_io_task(self,
                          obj_id,
                          histogram_16bit_numpy,
                          result_img,
                          thumbnail_img,
                          label):
        time_name = img_utils.get_name_with_time()
        detect_time = datetime.strptime(time_name, "%Y%m%d-%H%M%S").strftime("%Y-%m-%d %H:%M:%S")
        type_detect = 'OK' if label == DefectType.OK else 'NG'
        io_task = IOTask(
            task_type="detect_and_send",
            object_id=obj_id,
            data=histogram_16bit_numpy,
            metadata={
                "export_dir": self.export_dir,
                "type_detect": type_detect,
                "time_name": time_name,
                "result_img": result_img,
                "thumbnail_img": thumbnail_img,
                "client": self.client,
                "screen": Screen.SCREEN_D_1,
                "detect_time": detect_time,
            }
        )
        if self.io_handler:
            self.io_handler.submit_task(io_task)

    def stop(self):
        """Stop the visualization thread"""
        self._stop_event.set()
        logger.info("Visualization thread stopping...")


if __name__ == '__main__':
    import random
    from app.core.datatypes import BoundingBox


    def create_random_bounding_boxes(n: int, max_width: int, max_height: int) -> list[BoundingBox]:

        boxes = []
        MAX_BOX_SIZE = 100  # Kích thước tối đa cho một box để tránh quá lớn

        for _ in range(n):
            # Tạo chiều rộng và chiều cao ngẫu nhiên cho box
            box_width = random.randint(10, MAX_BOX_SIZE)
            box_height = random.randint(10, MAX_BOX_SIZE)

            x_min = random.randint(0, max_width - box_width)
            y_min = random.randint(0, max_height - box_height)

            # Tính toán tọa độ góc dưới bên phải
            x_max = x_min + box_width
            y_max = y_min + box_height

            # Tính toán các thuộc tính khác
            area = float(box_width * box_height)
            intensity = random.uniform(50.0, 1000.0)

            boxes.append(
                BoundingBox(
                    x_min=x_min,
                    y_min=y_min,
                    x_max=x_max,
                    y_max=y_max,
                    area=100,
                    intensity=100
                )
            )
        return boxes


    IMAGE_MASTER_PATH = r"C:\Users\doandv\Desktop\DIM\2810\images.jpg"
    RATIO_GRID = "6x6"
    # RATIO_GRID = None
    ROI_MASTER = "50, 50, 200, 200"
    # ROI_MASTER = "500, 99, 826, 1249"
    config = VisualConfig(
        master_img_path=IMAGE_MASTER_PATH,
        ratio_grid=RATIO_GRID,
        maser_roi=ROI_MASTER,
        show_his_height=600,
        show_his_width=900
    )
    visualizer = ROITileVisualizer(config)

    heatmap = np.zeros(shape=(6000, 2000, 3), dtype=np.uint8)
    img = np.zeros(shape=(6000, 2000), dtype=np.uint8)
    random_boxes = create_random_bounding_boxes(
        n=20,
        max_width=2000,
        max_height=6000
    )
    # result = visualizer.get_grid_image(heatmap, random_boxes, 600, 900, 'NG')
    result = visualizer.visualize_heatmap(img,
                                        heatmap,
                                        random_boxes,
                                        1,
                                        'NG')
    img_utils.draw_bounding_boxes(heatmap, random_boxes)
    resize_img = cv2.resize(heatmap, (900, 600))
    result_img = cv2.hconcat([resize_img, result])
    cv2.imshow("result", result_img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
