"""
Dot Detector is used to detect dot pattern in the image
"""
import math
import os.path
from typing import Dict, Optional

import cv2
import numpy as np

from app.config.app import app_config
from app.core.constants import DEFAULT_DOT_SCORE, DEFAULT_DOT_TEMPLATE_PATH
from app.core.enums import Screen
from app.utils import img_utils, common


class DotDetector:
    # Variables
    dot_boxes = []
    dot_centers = []
    top_points = []
    width: int = 1280
    height: int = 720
    # template
    template = None
    dot_template_resize: int = 0
    save_dot_box_cnt = 0
    box_dot_scores = []

    def __init__(self,
                 pattern_cols: int = 6,
                 pattern_rows: int = 3,
                 load_dot_file: str = DEFAULT_DOT_TEMPLATE_PATH,
                 dot_template_resize: Optional[int] = None,
                 ratio_perspective: Optional[float] = None,
                 client=None,
                 save_dot_box_dir: Optional[str] = app_config.dot_box_dir,
                 dot_score: float = DEFAULT_DOT_SCORE,
                 ):
        """
        Init Dot Detector

        :param pattern_cols: number of columns
        :param pattern_rows: number of rows

        :param load_dot_file: load dot file
        :param dot_template_resize: dot template resize
        :param save_dot_box_dir: Save dot box dir
        :param dot_score: Dot Score

        """
        self.pattern_cols = pattern_cols
        self.pattern_rows = pattern_rows
        self.dot_template_resize = dot_template_resize
        self.rate_perspective = ratio_perspective
        self.save_dot_box_dir = save_dot_box_dir
        self._load_template(load_dot_file)
        self.dot_score = dot_score
        self.client = client

    def _load_template(self, dot_path: str):
        """
        Load dot template

        :param dot_path: dot path
        """
        if not common.is_file_exists(dot_path):
            raise FileNotFoundError(f"File {dot_path} not found")

        with open(dot_path, 'rb') as f:
            image_bytes = f.read()
        nparr = np.frombuffer(image_bytes, np.uint8)

        gray_img = cv2.imdecode(nparr, cv2.IMREAD_GRAYSCALE)
        if self.dot_template_resize:
            self.template = cv2.resize(gray_img, (self.dot_template_resize, self.dot_template_resize))
        else:
            self.template = gray_img

    def detect_dot(self, img):
        """
        Detect dot in image
        """
        img_blur = img_utils.gaussian_blur(img, 35)
        binary_img = img_utils.get_binary_image_threshold(img_blur, 50)
        contours, _ = cv2.findContours(binary_img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for i, cnt in enumerate(contours):
            area = cv2.contourArea(cnt)
            if 100 < area < 50000:
                (px, py), _ = cv2.minEnclosingCircle(cnt)

                x0, y0, w, h = cv2.boundingRect(cnt)

                x1 = x0 + w
                y1 = y0 + h

                x2 = (x0 - 5) if (x0 - 5) > 0 else 0
                y2 = (y0 - 5) if (y0 - 5) > 0 else 0

                x3 = x0 + self.template.shape[1] + 5
                y3 = y0 + self.template.shape[0] + 5
                crop_src = img[y2:y3, x2:x3]

                b_height, b_width = y1 - y0, x1 - x0
                score = self._score_dot_match(crop_src, b_height, b_width)
                if score >= self.dot_score:
                    self.dot_boxes.append((x0, y0, x1, y1))
                    self.dot_centers.append((px, py))
                    self.save_dot_box_cnt += 1

                if self.save_dot_box_dir and len(crop_src) > 0 and score > 0:
                    crop_blur = img_utils.gaussian_blur(crop_src, 25)
                    crop_binary = img_utils.get_binary_image_threshold(crop_blur, 50)
                    save_score = str(math.floor(score * 100)).zfill(2)
                    if save_score not in self.box_dot_scores:
                        save_path = os.path.join(self.save_dot_box_dir, f"{save_score}.png")
                        img_utils.save_image(crop_binary, save_path)
                        self.box_dot_scores.append(save_score)
                        if self.client:
                            self.client.send(
                                screen=Screen.SCREEN_A_2_1,
                                data=save_path,
                                status_code="D023"
                            )

    def _score_dot_match(self, crop_img, b_height, b_width) -> float:
        """
        Score dot match

        :param crop_img: crop image
        :param b_height: box height
        :param b_width: box width

        :return: score of match
        """
        c_height, c_width = crop_img.shape[:2]
        if c_width == 0 or c_height == 0 or c_height < self.template.shape[0] or c_width < self.template.shape[1]:
            return False
        if b_height > c_height * 1.5 or b_width > c_width * 1.5:
            return False
        crop_blur = img_utils.gaussian_blur(crop_img, 5)
        crop_binary = img_utils.get_binary_image_threshold(crop_blur, 50)
        res = cv2.matchTemplate(crop_binary, self.template, cv2.TM_CCOEFF_NORMED)
        score = cv2.minMaxLoc(res)[1]
        return score

    def collect_top_dots(self, time_us: int) -> None:
        """
        Collect top dots

        :param time_us: time in microseconds
        """
        if not self.dot_boxes:
            return
        if not self.is_full_match_pattern():
            return
        four_points = self._calculate_four_points()
        top_left, _, _, _ = four_points
        self.top_points.append([top_left[0], top_left[1], time_us])

    def calculate_speed_of_dot_with_time(self):
        """
        Calculate speed of dot with time
        """
        if len(self.top_points) < 2:
            return None
        top_points = np.asarray(self.top_points)
        first = top_points[0]
        speed_values = []
        for i in range(1, len(top_points)):
            current = top_points[i]
            diff = np.abs(current - first)
            speed = diff / diff[2]
            speed_values.append(speed[:2])
        speed_pixel_y = []
        for i in range(1, len(top_points)):
            current = top_points[i]
            prev = top_points[i - 1]

            diff = np.abs(prev - current)

            pixel_y = diff[2] / diff[1]
            speed_pixel_y.append(pixel_y)

        speed_values = np.asarray(speed_values)
        speed_x = np.mean(speed_values[:, 0])
        speed_y = np.mean(speed_values[:, 1])
        speed_time_y = np.min(speed_pixel_y)
        return speed_x, speed_y, speed_time_y

    def _calculate_four_points(self):
        """
        Calculate four points
        """
        sums = np.array(self.dot_centers).sum(axis=1)
        differences = np.diff(self.dot_centers, axis=1).reshape(-1)

        # Identify the four extreme points
        top_left = self.dot_centers[np.argmin(sums)]
        top_right = self.dot_centers[np.argmin(differences)]
        bottom_left = self.dot_centers[np.argmax(differences)]
        bottom_right = self.dot_centers[np.argmax(sums)]
        return top_left, top_right, bottom_left, bottom_right

    def is_full_match_pattern(self) -> bool:
        """
        Check if full match pattern
        """
        return len(self.dot_boxes) == self.pattern_cols * self.pattern_rows

    def show_dot_boxes(self, img, is_show_perspective: bool = False):
        box_label_id = 0
        if self.pattern_cols * self.pattern_rows != len(self.dot_centers):
            raise Exception('Not match pattern cols or pattern rows')
        text_points = [0, self.pattern_rows - 1, self.pattern_rows * (self.pattern_cols - 1),
                       self.pattern_cols * self.pattern_rows - 1]
        for box, center in zip(self.dot_boxes, self.dot_centers):
            x0, y0, x1, y1 = box
            cv2.rectangle(img, (x0, y0), (x1, y1), (0, 0, 255))
            cv2.putText(img, str(box_label_id), (round(center[0]), round(center[1]) + 15), cv2.FONT_HERSHEY_PLAIN, 1,
                        (0, 0, 255))
            cv2.circle(img, (round(center[0]), round(center[1])), 3, (0, 0, 255), -1)
            box_label_id += 1
        if is_show_perspective:
            h, w = img.shape[:2]
            margin = 80
            result_points = []
            for t in text_points:
                x, y = map(int, self.dot_centers[t])
                result_points.append((x, y))
                text = f"{round(x), round(y)}"
                if y > h - margin:
                    cv2.putText(img, text, (x - 30, y - 30), cv2.FONT_HERSHEY_PLAIN, 1, (0, 255, 0), 1)
                else:
                    cv2.putText(img, text, (x - 30, y + 70), cv2.FONT_HERSHEY_PLAIN, 1, (0, 255, 0), 1)
            return result_points

    def calculate_distance_between_points(self, four_points):
        top_left, top_right, bottom_left, _ = four_points
        width = math.fabs(top_right[0] - top_left[0])
        height = math.fabs(bottom_left[1] - top_left[1])
        distance_x = width / (self.pattern_cols * 1.0)
        distance_y = height / (self.pattern_rows * 1.0)
        distance = max(distance_x, distance_y)
        return distance

    def calculate_dist_points(self, bl, distance):
        bl_y = int(bl[1])
        bl_x = int(bl[0])
        tl_x = int(bl_x)
        tl_y = int(bl_y - distance * self.pattern_rows)
        br_x = int(bl_x + distance * self.pattern_cols)
        br_y = int(bl_y)
        tr_x = int(br_x)
        tr_y = int(tl_y)
        return [tl_x, tl_y], [tr_x, tr_y], [br_x, br_y], [bl_x, bl_y]

    def calculate_new_size(self, distance, four_points, image_size):
        tl, tr, bl, br = four_points
        image_width, image_height = image_size
        t_width = math.fabs(tr[0] - tl[0])
        b_width = math.fabs(br[0] - bl[0])
        width = min(b_width, t_width)
        l_height = math.fabs(tl[1] - bl[1])
        r_height = math.fabs(tr[1] - br[1])
        height = min(l_height, r_height)
        predict_height = distance * self.pattern_rows
        predict_width = distance * self.pattern_cols
        new_height = (image_height * predict_height) / height
        new_width = (image_width * predict_width) / width
        return int(new_width), int(new_height)

    def calculate_point_in_new_size(self, top_left, new_size, dist_four_points):
        new_width, new_height = new_size
        new_x2 = dist_four_points[1][0] - dist_four_points[0][0]
        new_y2 = dist_four_points[2][1] - dist_four_points[1][1]

        ex = int(top_left[0] * (new_width / self.width))
        ey = int(top_left[1] * (new_height / self.height))

        dist_points = [ex, ey], [ex + new_x2, ey], [ex + new_x2, ey + new_y2], [ex, ey + new_y2]
        return dist_points

    def calculate_distance_from_points(self):
        distances = []
        for i in range(self.pattern_rows):
            start_index = i * self.pattern_rows
            end_index = (i + 1) * self.pattern_rows - 1
            points = self.dot_centers[start_index:end_index]
            # points = sorted(points, key=lambda x: x[0])
            for j in range(len(points) - 1):
                distance = math.fabs(points[j][1] - points[j + 1][1])
                distances.append(distance)
        return max(distances)

    @staticmethod
    def scale_ratio_perspective_with_dis_points(dis_points, ratio_perspective: float):
        tl, tr, br, bl = dis_points
        resize_tl = [int(tl[0] * ratio_perspective), int(tl[1] * ratio_perspective)]
        resize_tr = [int(tr[0] * ratio_perspective), int(tr[1] * ratio_perspective)]
        resize_br = [int(br[0] * ratio_perspective), int(br[1] * ratio_perspective)]
        resize_bl = [int(bl[0] * ratio_perspective), int(bl[1] * ratio_perspective)]
        return resize_tl, resize_tr, resize_br, resize_bl

    def export_perspective_setting(self) -> Optional[Dict]:
        # Calculate four points of source
        four_points = self._calculate_four_points()
        top_left, top_right, bottom_left, bottom_right = four_points
        # Calculate distance between points
        distance = self.calculate_distance_from_points()
        # Calculate new size
        new_width, new_height = self.calculate_new_size(distance, four_points,
                                                        (self.width, self.height))
        print(f"New size: {new_width}x{new_height}")
        # Calculate four points of destination
        dist_four_points = self.calculate_dist_points(bottom_left, distance)
        # Calculate point in new size
        dis_points = self.calculate_point_in_new_size(top_left, (new_width, new_height), dist_four_points)
        if self.rate_perspective:
            new_width, new_height = int(new_width * self.rate_perspective), int(new_height * self.rate_perspective)
            dis_points = self.scale_ratio_perspective_with_dis_points(dis_points, self.rate_perspective)

        perspective_settings = {
            "source": {
                "tl": list(top_left),
                "tr": list(top_right),
                "br": list(bottom_right),
                "bl": list(bottom_left)
            },
            "destination": {
                "tl": list(dis_points[0]),
                "tr": list(dis_points[1]),
                "br": list(dis_points[2]),
                "bl": list(dis_points[3])
            },
            "wrap_size": {
                "width": new_width,
                "height": new_height
            }
        }
        return perspective_settings

    def draw_four_points(self, img):
        four_points = self._calculate_four_points()
        top_left, top_right, bottom_left, bottom_right = four_points
        cv2.circle(img, (round(top_left[0]), round(top_left[1])), 3, (0, 255, 0), -1)
        cv2.circle(img, (round(top_right[0]), round(top_right[1])), 3, (0, 255, 0), -1)
        cv2.circle(img, (round(bottom_left[0]), round(bottom_left[1])), 3, (0, 255, 0), -1)
        cv2.circle(img, (round(bottom_right[0]), round(bottom_right[1])), 3, (0, 255, 0), -1)

    def sort_dot_center_points_by_angle(self):
        angle_tolerance = math.radians(2)
        points = np.array(self.dot_centers)
        points = points[np.argsort(points[:, 1])]
        rows = []
        current_row = [points[0]]

        ref_point = current_row[0]
        ref_angle = None

        for i in range(1, len(points)):
            dx = points[i][0] - ref_point[0]
            dy = points[i][1] - ref_point[1]
            angle = math.atan2(dy, dx)

            if ref_angle is None:
                ref_angle = angle
                current_row.append(points[i])
            else:
                if abs(angle - ref_angle) <= angle_tolerance:
                    current_row.append(points[i])
                else:
                    rows.append(sorted(current_row, key=lambda p: p[0]))
                    current_row = [points[i]]
                    ref_point = current_row[0]
                    ref_angle = None

        if current_row:
            rows.append(sorted(current_row, key=lambda p: p[0]))

        rows.sort(key=lambda row: np.mean([p[1] for p in row]))
        sorted_points = [point for row in rows for point in row]
        self.dot_centers = sorted_points
        return sorted_points

    def sort_dot_center_points(self):
        y_tolerance = 20
        points = np.array(self.dot_centers)
        points = points[np.argsort(points[:, 1])]
        rows = []
        current_row = [points[0]]
        for i in range(1, len(points)):
            if abs(points[i][1] - current_row[0][1]) <= y_tolerance:
                current_row.append(points[i])
            else:
                # Sắp xếp hàng theo x
                rows.append(sorted(current_row, key=lambda p: p[0]))
                current_row = [points[i]]
        if current_row:
            rows.append(sorted(current_row, key=lambda p: p[0]))

        rows.sort(key=lambda row: np.mean([p[1] for p in row]))
        sorted_points = [point for row in rows for point in row]
        self.dot_centers = sorted_points
        return sorted_points

    def export_speed_setting(self) -> Optional[Dict]:
        speed = self.calculate_speed_of_dot_with_time()
        if speed is None:
            return None
        points = []
        for t in self.top_points:
            points.append({
                "x": int(t[0]),
                "y": int(t[1]),
                "t": int(t[2])
            })
        data = {
            "top_points": points,
            "speed": {
                "speed_x": speed[0],
                "speed_y": speed[1],
                "pixel_y": speed[2]
            }
        }
        return data

    def calculate_new_size_with_margin(self, distance: float, margin: list):
        mt, mb, ml, mr = margin
        object_x = distance * self.pattern_cols
        object_y = distance * self.pattern_rows
        new_width = object_x + ml + mr
        new_height = object_y + mt + mb
        return int(new_width), int(new_height)

    def calculate_point_in_new_size_with_margin(self, distance: float, margin: list):
        mt, _, ml, _ = margin
        object_x = distance * self.pattern_cols
        object_y = distance * self.pattern_rows

        dis = [ml, mt], [int(object_x + ml), mt], [int(object_x + ml), int(object_y + mt)], [ml, int(object_y + mt)]
        return dis

    def export_perspective_setting_with_margin(self, margin: list) -> Optional[Dict]:
        # Calculate four points of source
        four_points = self._calculate_four_points()
        top_left, top_right, bottom_left, bottom_right = four_points
        # Calculate distance between points
        distance = self.calculate_distance_from_points()
        # Calculate new size
        new_width, new_height = self.calculate_new_size_with_margin(distance, margin)
        print(f"New size: {new_width}x{new_height}")

        dis_points = self.calculate_point_in_new_size_with_margin(distance, margin)

        if self.rate_perspective:
            new_width, new_height = int(new_width * self.rate_perspective), int(new_height * self.rate_perspective)
            dis_points = self.scale_ratio_perspective_with_dis_points(dis_points, self.rate_perspective)

        perspective_settings = {
            "source": {
                "tl": list(top_left),
                "tr": list(top_right),
                "br": list(bottom_right),
                "bl": list(bottom_left)
            },
            "destination": {
                "tl": list(dis_points[0]),
                "tr": list(dis_points[1]),
                "br": list(dis_points[2]),
                "bl": list(dis_points[3])
            },
            "wrap_size": {
                "width": new_width,
                "height": new_height
            }
        }
        return perspective_settings

    def clear_dot_boxes(self):
        self.dot_boxes = []
        self.dot_centers = []

    @staticmethod
    def show_status_export_speed(img, setting):
        text = ""
        if setting:
            text = "Complite."
        cv2.putText(img, text, (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2, cv2.LINE_AA)

    def is_vector_pattern_image(self, tolerance_angle=5):
        for r in range(self.pattern_rows):
            start_idx = r * self.pattern_cols
            end_idx = (r + 1) * self.pattern_cols - 1
            data_dot_center = self.dot_centers[start_idx:end_idx]
            if not data_dot_center:
                return False
            points = np.array(data_dot_center)
            vectors = []

            for p in range(len(points) - 1):
                vectors.append(points[p + 1] - points[p])
            if len(vectors) > 1:
                for v in range(len(vectors) - 1):
                    v1 = vectors[v]
                    v2 = vectors[v + 1]
                    dot_product = np.dot(v1, v2)
                    magnitude_v1 = np.linalg.norm(v1)
                    magnitude_v2 = np.linalg.norm(v2)
                    if magnitude_v1 == 0 or magnitude_v2 == 0:
                        continue
                    cosine_angle = dot_product / (magnitude_v1 * magnitude_v2)
                    cosine_angle = np.clip(cosine_angle, -1.0, 1.0)
                    angle_rad = np.arccos(cosine_angle)
                    angle_deg = np.degrees(angle_rad)
                    if not (abs(angle_deg) < tolerance_angle or abs(angle_deg - 180) < tolerance_angle):
                        return False
            distances = [np.linalg.norm(k) for k in vectors]
            if not distances:
                return True
            valid_distance = [d for d in distances if d > 1e-6]
            if not valid_distance:
                return True
        return True

    def identify_rows_columns_with_pixels(self, y_tolerance=20):
        coords_np = np.array([point for point in self.dot_centers])
        sorted_indices = np.lexsort((coords_np[:, 0], coords_np[:, 1]))
        sorted_coords = coords_np[sorted_indices]

        rows = []
        current_row = [sorted_coords[0]]

        for i in range(1, len(sorted_coords)):
            if abs(sorted_coords[i][1] - current_row[-1][1]) <= y_tolerance:
                current_row.append(sorted_coords[i])
            else:
                rows.append(current_row)
                current_row = [sorted_coords[i]]
        rows.append(current_row)

        num_rows = len(rows)

        num_cols = 0
        if num_rows > 0:
            for r_idx in range(len(rows)):
                rows[r_idx] = sorted(rows[r_idx], key=lambda p: p[0])
            for row in rows:
                num_cols = max(num_cols, len(row))
        if num_rows != self.pattern_rows or num_cols != self.pattern_cols:
            return False
        return True

    def sort_by_x(self):
        coords = np.array(self.dot_centers)
        self.dot_centers = coords[np.argsort(coords[:, 0])]

    def sort_by_y(self):
        coords = np.array(self.dot_centers)
        return coords[np.argsort(coords[:, 1])]

    def get_angle_vector(self):
        self.sort_by_x()
        index_start = 0
        index_end = self.pattern_rows - 1
        tl = self.dot_centers[index_start]
        bl = self.dot_centers[index_end]
        dx = bl[0] - tl[0]
        dy = bl[1] - tl[1]
        angle_rad = np.arctan2(dy, dx)
        angle_deg = np.degrees(angle_rad)
        return angle_deg

    def identify_rows_columns(self):
        self.sort_by_x()
        index_start = self.pattern_rows * (self.pattern_cols - 1)
        index_end = self.pattern_cols * self.pattern_rows - 1
        count_cols = self.get_cols_in_line(self.dot_centers, index_start, index_end)
        count_rows, indices_rows = self.count_points_on_line(self.dot_centers, 0, self.pattern_rows - 1)
        print(f"Count cols: {count_cols} - Count rows: {count_rows}")
        if count_rows != self.pattern_rows or count_cols != self.pattern_cols:
            return False
        return True

    def get_cols_in_line(self, dot_centers, index_start, index_end):
        count_cols_start, _ = self.count_points_on_line(dot_centers, 0, index_start)
        count_cols_end, _ = self.count_points_on_line(dot_centers, 0, index_end)
        if count_cols_end > count_cols_start:
            result_col = count_cols_end
        else:
            result_col = count_cols_start
        return result_col



    @staticmethod
    def count_points_on_line(points, start_idx, end_idx, tol=20):
        points = np.array(points)
        p1, p2 = points[start_idx], points[end_idx]

        line_vec = p2 - p1
        line_len = np.linalg.norm(line_vec)

        count = 0
        indices = []

        for i, p in enumerate(points):
            vec = p - p1
            cross = np.abs(np.cross(line_vec, vec)) / line_len
            dot = np.dot(vec, line_vec)
            if cross < tol and 0 - tol <= dot <= line_len ** 2 + tol:
                count += 1
                indices.append(i)

        return count, indices

    def clear(self):
        self.dot_boxes = []
        self.dot_centers = []
        self.top_points = []
