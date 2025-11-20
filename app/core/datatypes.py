from dataclasses import dataclass
from typing import Tuple, Optional, Dict, Any, List

import numpy as np

from app.config import IntrinsicSettings, PerspectiveSettings, SpeedSettings
from app.core.constants import DEFAULT_HEAT_KERNEL_SIZE, DEFAULT_HEAT_MINIMAL_AREA, DEFAULT_HEAT_MINIMAL_INTENSITY, \
    DEFAULT_HEAT_IMG_THRESHOLD, DEFAULT_DELTA_T, DEFAULT_MAX_EVENTS, DEFAULT_OBJ_MARGIN_PIXEL, \
    DEFAULT_SEG_MEDIAN_FILTER_SIZE, DEFAULT_SEG_IMG_THRESHOLD, DEFAULT_SEG_OPEN_KERNEL_SIZE, DEFAULT_SEG_OPEN_ITERS, \
    DEFAULT_SEG_MINIMAL_AREA, DEFAULT_OVERLAP, DEFAULT_SKIP_CALIBRATION, DEFAULT_CALIBRATION_OBJ_COUNT, \
    DEFAULT_CALIBRATION_ACTIVITY_THRESHOLD, DEFAULT_CALIBRATION_TRIGGER_ZONE_HEIGHT_PX, DEFAULT_IR_POV_DIFF_MS, \
    DEFAULT_POV_DURATION_US, DEFAULT_STOP_DELAY_MS, COLOR_TILE, COLOR_BOX, DEFAULT_HIGHLIGHT_THICKNESS_TILE, \
    DEFAULT_HIGHLIGHT_THICKNESS_BOX, DEFAULT_ACC_QUEUE_MIN_EVENTS
from app.core.enums import SensorFilter, ObjectCommand, IRType, CombineMethod
from app.utils import common


@dataclass
class HeatMapConfig:
    kernel_size: float = DEFAULT_HEAT_KERNEL_SIZE
    mask_threshold: float = DEFAULT_HEAT_IMG_THRESHOLD
    min_area: int = DEFAULT_HEAT_MINIMAL_AREA
    min_intensity: int = DEFAULT_HEAT_MINIMAL_INTENSITY


@dataclass
class BoundingBox:
    """Bounding box representation."""
    x_min: int
    y_min: int
    x_max: int
    y_max: int
    area: int
    intensity: float

    @property
    def width(self) -> int:
        return self.x_max - self.x_min

    @property
    def height(self) -> int:
        return self.y_max - self.y_min

    def to_tuple(self) -> Tuple[int, int, int, int]:
        """Convert to (x_min, y_min, x_max, y_max) tuple."""
        return self.x_min, self.y_min, self.x_max, self.y_max


@dataclass
class SensorReaderConfig:
    raw_path: Optional[str] = None
    use_sensor: bool = False
    bias_path: Optional[str] = None
    delta_t: int = DEFAULT_DELTA_T
    roi_setting: Optional[str] = None
    sensor_filter: Optional[int] = SensorFilter.NONE
    sensor_filter_threshold: Optional[int] = None
    sensor_reader_no_signal_timeout: Optional[int] = None
    events_batch_size: int = DEFAULT_ACC_QUEUE_MIN_EVENTS
    time_us_per_pixel:float=None

    def convert_to_window_roi(self):
        if self.roi_setting:
            roi_data = common.convert_to_device_roi(self.roi_setting)
            if roi_data:
                x1, y1, x2, y2 = tuple(roi_data)
                window_width = x2 - x1
                window_height = y2 - y1
                return x1, y1, window_width, window_height
        return None

    @property
    def roi_height(self):
        window_roi = self.convert_to_window_roi()
        if window_roi is not None:
            x1, y1, window_width, window_height = window_roi
            return window_height
        return None


@dataclass
class EventData:
    obj_id: int
    state: ObjectCommand
    obj_ir_time: Optional[float] = None
    events: Optional[np.ndarray] = None
    event_current_us: Optional[int] = None
    ir_source: Optional[IRType] = IRType.OBJ
    event_size: Optional[int] = 0
    sequence_num: int = 0
    first_event_us: Optional[int] = None



@dataclass
class SensorDisplayParams:
    sensor_width: int
    sensor_height: int
    on_value: int
    off_value: int
    center_value: int
    show_window_height: int
    show_window_width: int


@dataclass
class HistogramAccumulatorConfig:
    width: int
    height: int
    max_height: int
    on_value: int
    off_value: int
    intrinsic_setting: IntrinsicSettings
    perspective_setting: PerspectiveSettings
    speed_setting: SpeedSettings
    correction_speed_params: float
    roi_setting: Optional[str] = None
    max_events: int = DEFAULT_MAX_EVENTS
    calibration_obj_count: int = DEFAULT_CALIBRATION_OBJ_COUNT
    calibration_activity_threshold: int = DEFAULT_CALIBRATION_ACTIVITY_THRESHOLD
    calibration_trigger_zone_height_px: int = DEFAULT_CALIBRATION_TRIGGER_ZONE_HEIGHT_PX
    ir_pov_diff_ms: int = DEFAULT_IR_POV_DIFF_MS
    pov_duration_us: int = DEFAULT_POV_DURATION_US
    stop_delay_ms: int = DEFAULT_STOP_DELAY_MS
    obj_margin_pixel: int = DEFAULT_OBJ_MARGIN_PIXEL
    skip_calibration: Optional[int] = DEFAULT_SKIP_CALIBRATION


@dataclass
class OptimizedHisConfig:
    width: int
    height: int
    max_height: int
    on_value: int
    off_value: int
    intrinsic_setting: IntrinsicSettings
    perspective_setting: PerspectiveSettings
    speed_setting: SpeedSettings
    correction_speed_params: float
    max_events: int = DEFAULT_MAX_EVENTS
    # optimization parameters
    num_streams: int = 3
    enable_prefetch: bool = True
    kernel_threads_per_block: int = 256


@dataclass
class ObjectData:
    obj_id: int
    obj_ir_t1: Optional[float] = None
    obj_ir_t2: Optional[float] = None
    ev_obj_ir_t1: Optional[int] = None
    ev_obj_ir_t2: Optional[int] = None
    n_events: Optional[int] = 0
    ev_obj_offset_y1: Optional[int] = 0
    ev_obj_offset_y2: Optional[int] = 0
    coord_capture_y_at_start: Optional[float] = 0.0
    pre_obj_event_us: Optional[int] = 0


@dataclass
class NormalHisConfig:
    his_zero_value: int
    export_dir: Optional[str] = None
    show_width: int = 1280
    show_height: int = 720
    file_label: Optional[str] = None
    mask_his_cut_flag: bool = False


@dataclass
class IRSerialConfig:
    port: str
    baud_rate: int = 9600
    poll_interval: float = 0.0001
    source_type: IRType = IRType.OBJ
    min_obj_duration_ms: int = 100
    max_obj_duration_ms: int = 1000


@dataclass
class SegmentConfig:
    seg_median_filter_size: int = DEFAULT_SEG_MEDIAN_FILTER_SIZE
    seg_img_threshold: int = DEFAULT_SEG_IMG_THRESHOLD
    seg_open_kernel_size: int = DEFAULT_SEG_OPEN_KERNEL_SIZE
    seg_open_iters: int = DEFAULT_SEG_OPEN_ITERS
    seg_minimal_area: int = DEFAULT_SEG_MINIMAL_AREA

@dataclass
class GPUSegmentConfig:
    low_thresh: int
    high_thresh: int
    min_area: int
    closing_kernel_size: int
    large_closing_kernel_size: int = 21
    opening_kernel_size: int = 3


@dataclass
class OptiGpuSegmentConfig:
    threshold_value: int
    padding: int
    kernel_size: int


@dataclass
class InferSetting:
    learn_method: int
    m1_input_size: int
    m2_input_size: int
    backbone: str
    m1_weight_path: str
    m2_weight_path: str
    m1_patch_size: int
    m2_patch_size: int
    overlap: float = DEFAULT_OVERLAP
    combine_method: str = CombineMethod.MEAN


@dataclass
class INISection:
    name: str
    data: Dict[str, Any]
    comments: List[str] = None

    def __post_init__(self):
        if self.comments is None:
            self.comments = []


@dataclass
class LampConfig:
    ir_port: Optional[str] = None
    lamp_port: Optional[str] = None
    baud_rate: int = 9600


@dataclass
class IOTask:
    """Data structure cho IO tasks"""
    task_type: str  # "save_histogram", "send_pipe", "log"
    object_id: int
    data: any
    metadata: dict = None


@dataclass
class QueueMetrics:
    """Metrics for queue performance monitoring"""
    total_sent: int = 0
    dropped_data: int = 0
    dropped_commands: int = 0
    max_queue_depth: int = 0
    total_latency_ms: float = 0


@dataclass
class VisualConfig:
    master_img_path: Optional[str] = None
    maser_roi: Optional[str] = None
    ratio_grid: str = None
    show_his_height: int = None
    show_his_width: int = None
    color_tile: Tuple[int, int, int] = COLOR_TILE
    color_box: str = COLOR_BOX
    thickness_tile: int = DEFAULT_HIGHLIGHT_THICKNESS_TILE
    thickness_box: int = DEFAULT_HIGHLIGHT_THICKNESS_BOX

    @property
    def use_grid(self):
        return self.master_img_path is not None and self.maser_roi is not None
