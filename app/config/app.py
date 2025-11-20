import os
from typing import Optional, List

from app.core.constants import (
    DEFAULT_APP_DEBUG,
    DEFAULT_USE_SENSOR,
    DEFAULT_DELTA_T,
    DEFAULT_SENSOR_FILTER,
    DEFAULT_SENSOR_FILTER_THRESHOLD,
    DEFAULT_PATTERN_COLS,
    DEFAULT_PATTERN_ROWS,
    DEFAULT_DOT_SCORE,
    DEFAULT_HISTOGRAM_ADD_PIXEL_PARAMS,
    DEFAULT_ON_EVENT_VALUE,
    DEFAULT_OFF_EVENT_VALUE,
    DEFAULT_CENTER_VALUE,
    DEFAULT_HISTOGRAM_ZERO,
    DEFAULT_ADD_QUEUE_FLAG,
    DEFAULT_SEGMENT_METHOD,
    DEFAULT_HIS_BLUR_KERNEL_SIZE,
    DEFAULT_SEG_MEDIAN_FILTER_SIZE,
    DEFAULT_SEG_IMG_THRESHOLD,
    DEFAULT_SEG_OPEN_KERNEL_SIZE,
    DEFAULT_SEG_OPEN_ITERS,
    DEFAULT_SEG_MINIMAL_AREA,
    DEFAULT_LEARN_METHOD,
    DEFAULT_BACKBONE,
    DEFAULT_INPUT_SIZE,
    DEFAULT_PATCH_SIZE,
    DEFAULT_COMBINE_METHOD,
    DEFAULT_HEAT_KERNEL_SIZE,
    DEFAULT_HEAT_MINIMAL_AREA,
    DEFAULT_HEAT_IMG_THRESHOLD,
    DEFAULT_HEAT_MINIMAL_INTENSITY,
    DEFAULT_HIS_MAX_HEIGHT,
    DEFAULT_OBJ_MARGIN_PIXEL,
    DEFAULT_OVERLAP,
    DEFAULT_MIN_IR_OBJ_DURATION_MS,
    DEFAULT_MAX_IR_OBJ_DURATION_MS,
    DEFAULT_SKIP_CALIBRATION,
    DEFAULT_CALIBRATION_OBJ_COUNT,
    DEFAULT_CALIBRATION_ACTIVITY_THRESHOLD,
    DEFAULT_CALIBRATION_TRIGGER_ZONE_HEIGHT_PX,
    DEFAULT_IR_POV_DIFF_MS,
    DEFAULT_STOP_DELAY_MS,
    DEFAULT_SEG_THRESHOLD,
    DEFAULT_SEG_PADDING,
    DEFAULT_SEG_KERNEL_SIZE
)
from app.core.enums import Delimiter


## Common utils
def _load_int_env(
        key: str,
        default: Optional[int] = None) -> Optional[int]:
    if os.getenv(key, None) is None:
        return default
    return int(os.getenv(key))


def _load_float_env(
        key: str,
        default: Optional[float] = None) -> Optional[float]:
    if os.getenv(key, None) is None:
        return default
    return float(os.getenv(key))


def _load_list_int_env(
        key: str,
        default: Optional[List[int]] = None,
        delimiter: str = Delimiter.COMMA) -> Optional[List[int]]:
    if os.getenv(key, None) is None:
        return default
    env_data: str = os.getenv(key)
    values = env_data.split(delimiter)
    return [int(value.strip()) for value in values if value.strip()]


class AppConfig:
    #### App debug
    debug: int = int(os.getenv('DEBUG', DEFAULT_APP_DEBUG))
    #### Sensor setting
    raw_path: Optional[str] = os.getenv('RAW_PATH', None)
    use_sensor: int = int(os.getenv('USE_SENSOR', DEFAULT_USE_SENSOR))
    bias_path: Optional[str] = os.getenv('BIAS_PATH', None)
    delta_t: int = int(os.getenv('DELTA_T', DEFAULT_DELTA_T))
    roi_setting: Optional[str] = os.getenv('I_ROI', None)
    sensor_filter: int = int(os.getenv("SENSOR_FILTER", DEFAULT_SENSOR_FILTER))
    sensor_filter_threshold: int = int(os.getenv('SENSOR_FILTER_THRESHOLD', DEFAULT_SENSOR_FILTER_THRESHOLD))
    #### Calibration setting
    intrinsics_path: Optional[str] = os.getenv('INTRINSIC_PATH', None)
    perspective_path: Optional[str] = os.getenv('PERSPECTIVE_PATH', None)
    speed_path: Optional[str] = os.getenv('SPEED_PATH', None)
    #### Dot pattern setting
    pattern_path: Optional[str] = os.getenv('PATTERN_PATH', None)
    dot_pattern_path: Optional[str] = os.getenv('DOT_PATTERN_PATH', None)
    resize_dot_pattern: Optional[int] = _load_int_env('RESIZE_DOT_PATTERN', None)
    pattern_cols: int = _load_int_env('PATTERN_COLS', DEFAULT_PATTERN_COLS)
    pattern_rows: int = _load_int_env('PATTERN_ROWS', DEFAULT_PATTERN_ROWS)
    dot_box_dir: Optional[str] = os.getenv('DOT_BOX_DIR', None)
    dot_score: int = _load_float_env('DOT_SCORE', DEFAULT_DOT_SCORE)
    margin: Optional[List[int]] = _load_list_int_env('MARGIN', None)
    ratio_perspective: Optional[float] = _load_float_env('RATIO_PERSPECTIVE', None)
    #### export directory script
    export_dir: Optional[str] = os.getenv('EXPORT_DIR', None)
    #### histogram setting
    histogram_add_pixel_params: Optional[float] = _load_float_env('HISTOGRAM_ADD_PIXEL_PARAMS',
                                                                  DEFAULT_HISTOGRAM_ADD_PIXEL_PARAMS)
    on_event_his_value: int = _load_int_env('ON_EVENT_HIS_VALUE', DEFAULT_ON_EVENT_VALUE)
    off_event_his_value: int = _load_int_env('OFF_EVENT_HIS_VALUE', DEFAULT_OFF_EVENT_VALUE)
    center_value: int = _load_int_env('CENTER_HIS_VALUE', DEFAULT_CENTER_VALUE)
    his_zero_value: int = _load_int_env('HISTOGRAM_ZERO', DEFAULT_HISTOGRAM_ZERO)
    add_queue_flag: int = _load_int_env('ADD_QUEUE_FLAG', DEFAULT_ADD_QUEUE_FLAG)
    max_height: int = _load_int_env('HIS_MAX_HEIGHT', DEFAULT_HIS_MAX_HEIGHT)

    #### Cut histogram settings
    mask_his_cut_flag = _load_int_env('MASK_HIS_CUT_FLAG', 1)
    segment_method: int = _load_int_env('SEGMENT_METHOD', DEFAULT_SEGMENT_METHOD)
    # Histogram blur
    his_blur_kernel_size: int = _load_int_env('HIS_BLUR_KERNEL_SIZE', DEFAULT_HIS_BLUR_KERNEL_SIZE)
    # Cut method 1: Segment
    seg_median_filter_size: int = _load_int_env('SEG_MEDIAN_FILTER_SIZE', DEFAULT_SEG_MEDIAN_FILTER_SIZE)
    seg_img_threshold: int = _load_int_env('SEG_IMG_THRESHOLD', DEFAULT_SEG_IMG_THRESHOLD)
    seg_open_kernel_size: int = _load_int_env('SEG_OPEN_KERNEL_SIZE', DEFAULT_SEG_OPEN_KERNEL_SIZE)
    seg_open_iters: int = _load_int_env('SEG_OPEN_ITERS', DEFAULT_SEG_OPEN_ITERS)
    seg_minimal_area: int = _load_int_env('SEG_MINIMAL_AREA', DEFAULT_SEG_MINIMAL_AREA)

    #### Fast flow settings
    learn_method: int = _load_int_env('LEARN_METHOD', DEFAULT_LEARN_METHOD)
    backbone: str = os.getenv('BACKBONE', DEFAULT_BACKBONE)
    m1_input_size: int = _load_int_env('M1_INPUT_SIZE', DEFAULT_INPUT_SIZE)
    m1_patch_size: int = _load_int_env('M1_PATCH_SIZE', DEFAULT_PATCH_SIZE)
    m1_weight_path: Optional[str] = os.getenv('M1_WEIGHT_PATH', None)
    m2_input_size: int = _load_int_env('M2_INPUT_SIZE', DEFAULT_INPUT_SIZE)
    m2_patch_size: int = _load_int_env('M2_PATCH_SIZE', DEFAULT_PATCH_SIZE)
    m2_weight_path: Optional[str] = os.getenv('M2_WEIGHT_PATH', None)
    combine_method: Optional[str] = os.getenv('COMBINE_METHOD', DEFAULT_COMBINE_METHOD)
    overlap: float = _load_float_env('OVERLAP', DEFAULT_OVERLAP)

    #### Heatmap processor
    heat_kernel_size: int = _load_int_env('HEAT_KERNEL_SIZE', DEFAULT_HEAT_KERNEL_SIZE)
    heat_min_area: int = _load_int_env('HEAT_MINIMAL_AREA', DEFAULT_HEAT_MINIMAL_AREA)
    heat_threshold: int = _load_int_env('HEAT_IMG_THRESHOLD', DEFAULT_HEAT_IMG_THRESHOLD)
    heat_min_intensity: int = _load_int_env('HEAT_MINIMA_INTENSITY', DEFAULT_HEAT_MINIMAL_INTENSITY)

    #### SPLIT HISTOGRAM
    min_ir_obj_duration_ms: int = _load_int_env('MIN_IR_OBJ_DURATION_MS', DEFAULT_MIN_IR_OBJ_DURATION_MS)
    max_ir_obj_duration_ms: int = _load_int_env('MAX_IR_OBJ_DURATION_MS', DEFAULT_MAX_IR_OBJ_DURATION_MS)
    skip_calibration: int = _load_int_env('SKIP_CALIBRATION', DEFAULT_SKIP_CALIBRATION)
    calibration_obj_count: int = _load_int_env('CALIBRATION_OBJ_COUNT', DEFAULT_CALIBRATION_OBJ_COUNT)
    calibration_activity_threshold: int = _load_int_env('CALIBRATION_ACTIVITY_THRESHOLD',
                                                        DEFAULT_CALIBRATION_ACTIVITY_THRESHOLD)
    calibration_trigger_zone_height_px: int = _load_int_env('CALIBRATION_TRIGGER_ZONE_HEIGHT_PX',
                                                            DEFAULT_CALIBRATION_TRIGGER_ZONE_HEIGHT_PX)

    ir_pov_diff_ms: int = _load_int_env('IR_POV_DIFF_MS', DEFAULT_IR_POV_DIFF_MS)
    stop_delay_ms: int = _load_int_env('STOP_DELAY_MS', DEFAULT_STOP_DELAY_MS)
    ## Cut obj margin
    obj_margin_pixel: int = _load_int_env('OBJ_MARGIN_PIXEL', DEFAULT_OBJ_MARGIN_PIXEL)

    ## SENSOR_READER_NO_SIGNAL_TIMEOUT
    sensor_reader_no_signal_timeout = _load_float_env('SENSOR_READER_NO_SIGNAL_TIMEOUT', None)
    draw_line_mode = _load_int_env('DRAW_LINE_MODE', 0)

    #### UI
    show_image_window = os.getenv('SHOW_IMAGE_WINDOW', None)
    show_his_image_window = os.getenv('SHOW_HIS_IMAGE_WINDOW', None)

    ### Visual and grid size
    image_master_path = os.getenv('IMAGE_MASTER_PATH', None)
    ratio_grid = os.getenv('RATIO_GRID', None) ### row x col 3x4
    roi_master = os.getenv('ROI_MASTER', None) ### (x1,y1,x2,y2)

    ### OptiGpuSegmentConfig
    seg_threshold: int = _load_int_env('SEG_THRESHOLD', DEFAULT_SEG_THRESHOLD)
    seg_padding: int = _load_int_env('SEG_PADDING', DEFAULT_SEG_PADDING)
    seg_kernel_size: int = _load_int_env('SEG_KERNEL_SIZE', DEFAULT_SEG_KERNEL_SIZE)

    label = os.getenv('LABEL', None)
    mode = os.getenv('MODE', None)


app_config = AppConfig()
