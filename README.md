# EVS Logic - Event-Based Vision System

[![Build Status][build-badge]][build-link]
[![License][license-badge]][license-link]
[![Platform][platform-badge]][platform-link]

[English](#english) | [Tiếng Việt](#tiếng-việt)

---

## English

### Overview

**EVS Logic** is a high-performance backend for event-based vision systems, designed for industrial computer vision and product defect detection. Built with Python, it leverages powerful libraries like **PyTorch**, **OpenCV**, and **NumPy** for image processing and AI inference tasks.

The system follows a client-server architecture where this application acts as the **client**, performing heavy computational tasks and communicating with a server application (UI) via **Windows Named Pipes**.

### Key Features

- **Event-Based Vision Processing**: Real-time processing of event camera data (Prophesee sensors)
- **AI-Powered Defect Detection**: FastFlow anomaly detection for industrial quality control
- **GPU Acceleration**: CUDA/CuPy support for high-performance image processing
- **Flexible Configuration**: Environment-based configuration system
- **Multi-threaded Architecture**: Efficient parallel processing with queue-based communication
- **Hardware Integration**: Serial communication with IR sensors, lamps, and triggers
- **Calibration Tools**: Perspective correction, speed calibration, and intrinsic camera calibration

### System Requirements

**Operating System:**
- **Windows** (required due to Windows Named Pipes dependency via `pywin32`)

**Software:**
- **Python 3.8+**
- **CUDA-capable GPU** (recommended for GPU acceleration)
- Dependencies listed in `requirements.txt`
- **PyArmor** (optional, for code encryption): `pip install pyarmor`

**Hardware (Optional):**
- Event-based camera (Prophesee/Metavision compatible)
- IR sensors for object detection
- Serial-controlled lighting systems

### Installation

#### 1. Clone the Repository

```bash
git clone https://github.com/your-username/evs-logic.git
cd evs-logic
```

#### 2. Create Virtual Environment

```bash
python -m venv .venv
.venv\Scripts\activate  # Windows
```

#### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

#### 4. Environment Configuration (`.env`)

Create a `.env` file from the example:

```bash
copy example.env .env
```

Edit the `.env` file with your specific paths and parameters. Key variables include:

- **Sensor Settings**: `RAW_PATH`, `BIAS_PATH`, `DELTA_T`, `USE_SENSOR`
- **Calibration**: `INTRINSIC_PATH`, `PERSPECTIVE_PATH`, `SPEED_PATH`
- **Dot Pattern**: `PATTERN_PATH`, `DOT_PATTERN_PATH`, `PATTERN_COLS`, `PATTERN_ROWS`
- **AI Model**: `M1_WEIGHT_PATH`, `M1_INPUT_SIZE`, `LEARN_METHOD`
- **Processing**: `HISTOGRAM_ADD_PIXEL_PARAMS`, `SKIP_FRAME`, `CENTER_HIS_VALUE`

#### 5. Hardware Configuration (`.ini`)

Create a hardware configuration file:

```bash
copy example.ini config.ini
```

Configure serial ports for hardware devices:

- `[obj_ir]`: Object detection IR sensor
- `[ai_ir]`: AI processing IR sensor
- `[lamp_ir]`: Lamp IR sensor
- `[lamp]`: Main lamp control port

### Project Structure

```
evs-logic/
├── app/                        # Core application modules
│   ├── acceleration/           # GPU/CPU acceleration kernels
│   ├── ai/                     # AI models and pipelines
│   │   ├── datasets/          # Dataset loaders
│   │   ├── models/            # FastFlow and other models
│   │   └── pipelines/         # Inference and training pipelines
│   ├── config/                # Configuration management
│   ├── core/                  # Core data types, constants, loggers
│   ├── event_processing/      # Event camera processing
│   ├── hardware/              # Hardware communication
│   │   ├── event_sensor/     # Event camera interface
│   │   └── serial_devices/   # Serial device controllers
│   ├── pipe/                  # Named pipe communication
│   └── utils/                 # Utility functions
├── flows/                     # Executable workflows
│   ├── settings/             # Calibration scripts
│   ├── tile/                 # Tile factory processing
│   ├── fastflow/             # Model training/inference
│   └── experiments/          # Experimental features
├── data/                      # Data directory (not in repo)
│   ├── dot_pattern/          # Dot pattern templates
│   ├── dot_templates/        # Template matching images
│   └── out/                  # Output directory
├── .env                       # Environment configuration
├── config.ini                 # Hardware configuration
└── requirements.txt           # Python dependencies
```

### Usage

This is **not a standalone application**. It runs as a background process launched by a main server/UI application.

#### Running Workflows

**Histogram Processing (without AI detection):**
```bash
python flows/tile/ir_histogram.py
```

**Full IR Detection with AI:**
```bash
python flows/tile/ir_detection.py
```

**Calibration Tools:**
```bash
# Export perspective settings
python flows/settings/export_perspective_settings_margin.py

# Export speed calibration
python flows/settings/export_speed_settings.py

# Export dot pattern
python flows/settings/export_dot_pattern_image.py
```

**Model Training:**
```bash
python flows/fastflow/train_cli.py
```

**Model Inference:**
```bash
python flows/fastflow/gen_cli.py
```

### Workflows Description

#### `flows/settings/` - Calibration and Configuration

- **`export_dot_pattern_image.py`**: Process dot pattern images to create reference templates
- **`export_perspective_settings_margin.py`**: Calculate and save perspective transformation matrices
- **`export_speed_settings.py`**: Calibrate and save speed-related parameters

#### `flows/tile/` - Tile Factory Processing

- **`ir_histogram.py`**: Create and process histograms from IR sensor data
- **`ir_detection.py`**: Full pipeline with AI-based defect detection

#### `flows/fastflow/` - AI Model Training

- **`train_cli.py`**: CLI for training FastFlow anomaly detection models
- **`gen_cli.py`**: CLI for running inference with trained models

#### `flows/pipe/` - Communication Testing

- **`base_pipe_server.py`**: Simple server for testing Named Pipe communication

### Code Encryption and Distribution

The project includes `run_encrypt.bat` for code obfuscation using PyArmor:

```bash
run_encrypt.bat
```

This script will:
1. Create a `dist/` directory
2. Encrypt source code in `app/` and `flows/` using PyArmor
3. Copy necessary files (`.env`, `data/`, etc.) to `dist/`
4. Keep computation kernels (`cpu_kernels.py`, `gpu_kernels.py`) unencrypted for performance
5. Generate a deployment-ready distribution

### Architecture

#### Multi-threaded Processing Pipeline

**Standard Flow (with Calibration: `SKIP_CALIBRATION=0`)**

```
Event Camera / RAW File
        ↓
   SensorReader ← (IR Sensor START/END signals)
        ↓
   EventQueue
        ↓
HistogramAccumulator
        ↓
  [CALIBRATION PHASE]
        ↓
  (Collect N objects)
        ↓
  (Calculate statistics)
        ↓
  (Auto-adjust parameters)
        ↓
  [PRODUCTION PHASE]
        ↓
  NormalHistogram
        ↓
  ┌─────┴──────┐
  ↓            ↓
Display    AI Inference
Queue      (FastFlow)
  ↓            ↓
UI Show   HeatmapProcessor
             ↓
       DefectDetection
             ↓
       NamedPipe → UI Server
```

**Fast Flow (Skip Calibration: `SKIP_CALIBRATION=1`)**

```
Event Camera / RAW File
        ↓
   SensorReader ← (IR Sensor START/END signals)
        ↓
   EventQueue
        ↓
HistogramAccumulator
        ↓
  [SKIP CALIBRATION] ← (Use predefined settings)
        ↓
  NormalHistogram ← (Immediate processing)
        ↓
  ┌─────┴──────┐
  ↓            ↓
Display    AI Inference
Queue      (FastFlow)
  ↓            ↓
UI Show   HeatmapProcessor
             ↓
       DefectDetection
             ↓
       NamedPipe → UI Server
```

#### Calibration Flow Comparison

| Aspect | SKIP_CALIBRATION=0 | SKIP_CALIBRATION=1 |
|--------|-------------------|-------------------|
| **Initial Phase** | Wait for N objects (`CALIBRATION_OBJ_COUNT`) | Start processing immediately |
| **Speed Adjustment** | Auto-calculate from collected data | Use predefined `SPEED_PATH` settings |
| **Activity Threshold** | Calculate from `CALIBRATION_ACTIVITY_THRESHOLD` | Use fixed threshold values |
| **Trigger Zone** | Dynamic based on `CALIBRATION_TRIGGER_ZONE_HEIGHT_PX` | Use static zone height |
| **Startup Time** | Slower (calibration phase required) | Faster (no calibration wait) |
| **Use Case** | First-time setup, new products | Production with known parameters |

#### Key Components

- **SensorReader**: Reads event data from camera or RAW files, processes ROI and filters
- **HistogramAccumulator**: Converts events to histogram images with perspective correction
- **GpuSegmentHistogram**: GPU-accelerated image segmentation and object detection
- **AIThread**: Runs FastFlow inference for anomaly detection with configurable models
- **IRListener**: Monitors IR sensors for object triggers (START/END signals)
- **NamedPipeClient**: Sends JSON results to UI application via Windows Named Pipes
- **NormalHistogramThread**: Processes histograms, applies segmentation, queues for AI

### Environment Variables Reference

#### General Settings

| Variable | Type | Default | Description | Example |
|----------|------|---------|-------------|---------|
| `DEBUG` | int | `0` | Enable debug logging (0=off, 1=on) | `0` |

#### Sensor Configuration

| Variable | Type | Default | Description | Example |
|----------|------|---------|-------------|---------|
| `RAW_PATH` | str | None | Path to raw event data file (.raw) | `C:\Data\recording.raw` |
| `USE_SENSOR` | int | `0` | Use physical sensor (1) or file (0) | `1` |
| `BIAS_PATH` | str | None | Path to sensor bias calibration file (.bias) | `C:\Data\recording.bias` |
| `DELTA_T` | int | `8000` | Event accumulation time window (microseconds) | `8000` |
| `I_ROI` | str | None | Region of interest (format: `WxH-X0xY0`) | `300x300-900x500` |
| `SENSOR_FILTER` | int | `0` | Event filter type (0=None, 1=STC, 2=Trail) | `0` |
| `SENSOR_FILTER_THRESHOLD` | int | `6000` | Filter threshold value (microseconds) | `6000` |
| `SENSOR_READER_NO_SIGNAL_TIMEOUT` | float | None | Timeout when no signal detected (seconds) | `3.0` |

#### Calibration Files

| Variable | Type | Default | Description | Example |
|----------|------|---------|-------------|---------|
| `INTRINSIC_PATH` | str | None | Camera intrinsic parameters JSON file | `intrinsics.json` |
| `PERSPECTIVE_PATH` | str | None | Perspective transformation matrix JSON | `perspective.json` |
| `SPEED_PATH` | str | None | Speed calibration parameters JSON | `speed.json` |

#### Dot Pattern Detection (for Calibration)

| Variable | Type | Default | Description | Example |
|----------|------|---------|-------------|---------|
| `PATTERN_PATH` | str | None | Dot pattern template image | `pattern_0.png` |
| `DOT_PATTERN_PATH` | str | None | Single dot template for matching | `35.png` |
| `RESIZE_DOT_PATTERN` | int | None | Resize percentage for dot pattern | `90` |
| `PATTERN_COLS` | int | `6` | Number of dot pattern columns | `6` |
| `PATTERN_ROWS` | int | `3` | Number of dot pattern rows | `3` |
| `DOT_SCORE` | float | `0.7` | Dot matching score threshold (0-1) | `0.7` |
| `MARGIN` | str | None | Crop margins: top,bottom,left,right (pixels) | `150,150,200,200` |
| `RATIO_PERSPECTIVE` | float | None | Perspective transformation ratio | `1.0` |
| `DOT_BOX_DIR` | str | None | Directory to save detected dot boxes | `C:\Data\boxes` |

#### Histogram Processing

| Variable | Type | Default | Description | Example |
|----------|------|---------|-------------|---------|
| `HISTOGRAM_ADD_PIXEL_PARAMS` | float | `1.0` | Pixel enhancement/correction factor | `1.0` |
| `ADD_PIXEL_DELTA` | float | `0.05` | Delta for pixel addition | `0.05` |
| `ON_EVENT_HIS_VALUE` | int | `5` | Pixel intensity for ON events | `5` |
| `OFF_EVENT_HIS_VALUE` | int | `5` | Pixel intensity for OFF events | `5` |
| `CENTER_HIS_VALUE` | int | `128` | Background/center pixel value | `128` |
| `HISTOGRAM_ZERO` | int | `1` | Pixel value for zero/empty regions | `1` |
| `HIS_MAX_HEIGHT` | int | `1200` | Maximum histogram height (pixels) | `1200` |
| `SKIP_FRAME` | int | `20` | Number of initial frames to skip | `20` |
| `ADD_QUEUE_FLAG` | int | `1` | Enable adding to processing queue (0/1) | `1` |
| `SAVE_FRAME_FLAG` | int | `1` | Enable saving histogram frames (0/1) | `1` |
| `MASK_HIS_CUT_FLAG` | int | `0` | Enable histogram mask cutting (0/1) | `0` |

#### Segmentation Methods

| Variable | Type | Default | Description | Example |
|----------|------|---------|-------------|---------|
| `SEGMENT_METHOD` | int | `0` | Segmentation method (0=Refined, 1=Segment) | `0` |
| `HIS_BLUR_KERNEL_SIZE` | int | `5` | Gaussian blur kernel size (odd number) | `5` |
| **Segment Method (Method 1)** |
| `SEG_MEDIAN_FILTER_SIZE` | int | `5` | Median filter kernel size | `5` |
| `SEG_IMG_THRESHOLD` | int | `128` | Binary threshold value (0-255) | `128` |
| `SEG_OPEN_KERNEL_SIZE` | int | `3` | Morphological opening kernel size | `3` |
| `SEG_OPEN_ITERS` | int | `1` | Opening operation iterations | `1` |
| `SEG_MINIMAL_AREA` | int | `500` | Minimum contour area (pixels) | `500` |
| **Refined Method (Method 0)** |
| `MASK_IMG_THRESH_1` | int | `100` | First threshold for refined method | `100` |
| `MASK_IMG_THRESH_2` | int | `200` | Second threshold for refined method | `200` |
| `MASK_MINIMAL_AREA` | int | `500` | Minimum object area (pixels) | `500` |

#### AI Model Configuration (FastFlow)

| Variable | Type | Default | Description | Example |
|----------|------|---------|-------------|---------|
| `LEARN_METHOD` | int | `0` | Learning method (0=Patch, 1=Parallel) | `0` |
| `BACKBONE` | str | `wide_resnet50_2` | CNN backbone architecture | `wide_resnet50_2` |
| `COMBINE_METHOD` | str | `mean` | Anomaly map combination (sum/mean/max/min) | `mean` |
| `OVERLAP` | float | `0.0` | Patch overlap ratio (0.0-1.0) | `0.5` |
| **Model 1 (Primary or Single Model)** |
| `M1_INPUT_SIZE` | int | `256` | Model 1 input image size (pixels) | `448` |
| `M1_PATCH_SIZE` | int | `256` | Model 1 patch extraction size | `448` |
| `M1_WEIGHT_PATH` | str | None | Path to Model 1 weights (.pth file) | `weights.pth` |
| **Model 2 (Parallel Mode Only)** |
| `M2_INPUT_SIZE` | int | `256` | Model 2 input image size (pixels) | `448` |
| `M2_PATCH_SIZE` | int | `256` | Model 2 patch extraction size | `448` |
| `M2_WEIGHT_PATH` | str | None | Path to Model 2 weights (.pth file) | `weights2.pth` |

#### Heatmap Post-Processing

| Variable | Type | Default | Description | Example |
|----------|------|---------|-------------|---------|
| `HEAT_KERNEL_SIZE` | int | `5` | Gaussian blur kernel for heatmap | `5` |
| `HEAT_MINIMAL_AREA` | int | `100` | Minimum defect area (pixels) | `100` |
| `HEAT_IMG_THRESHOLD` | int | `128` | Heatmap binary threshold (0-255) | `128` |
| `HEAT_MINIMA_INTENSITY` | int | `50` | Minimum intensity for detection | `50` |

#### Calibration Control

| Variable | Type | Default | Description | Example |
|----------|------|---------|-------------|---------|
| `SKIP_CALIBRATION` | int | `0` | **Skip auto-calibration (0=calibrate, 1=skip)** | `1` |
| `CALIBRATION_OBJ_COUNT` | int | `10` | Objects needed for calibration phase | `10` |
| `CALIBRATION_ACTIVITY_THRESHOLD` | int | `1000` | Activity threshold for valid calibration | `1000` |
| `CALIBRATION_TRIGGER_ZONE_HEIGHT_PX` | int | `100` | Trigger zone height (pixels) | `100` |

#### Timing and IR Sensor Control

| Variable | Type | Default | Description | Example |
|----------|------|---------|-------------|---------|
| `MIN_IR_OBJ_DURATION_MS` | int | `100` | Minimum valid object duration (ms) | `100` |
| `MAX_IR_OBJ_DURATION_MS` | int | `5000` | Maximum valid object duration (ms) | `5000` |
| `IR_POV_DIFF_MS` | int | `50` | IR point-of-view time difference (ms) | `50` |
| `STOP_DELAY_MS` | int | `100` | Delay before stopping (ms) | `100` |
| `OBJ_MARGIN_PIXEL` | int | `0` | Object boundary margin (pixels) | `10` |

#### Display Windows

| Variable | Type | Default | Description | Example |
|----------|------|---------|-------------|---------|
| `SHOW_IMAGE_WINDOW` | str | None | Sensor display window size (WxH) | `800x600` |
| `SHOW_HIS_IMAGE_WINDOW` | str | None | Histogram display window size (WxH) | `800x600` |
| `DRAW_LINE_MODE` | int | `0` | Enable drawing guide lines (0/1) | `1` |

#### Export and Output

| Variable | Type | Default | Description | Example |
|----------|------|---------|-------------|---------|
| `EXPORT_DIR` | str | None | Directory for exported results/logs | `C:\Data\output` |

### Development

#### Adding New Workflows

1. Create a new Python file in the appropriate `flows/` subdirectory
2. Import necessary modules from `app/`
3. Use `argparse` for CLI arguments
4. Load configuration from `.env` using `app.config.app_config`
5. Implement the workflow logic

#### Extending AI Models

1. Add new model definitions in `app/ai/models/`
2. Create inference pipelines in `app/ai/pipelines/`
3. Update configuration in `app/config/app.py`
4. Add environment variables to `example.env`

### Troubleshooting

**GPU Out of Memory:**
- Reduce `M1_INPUT_SIZE` and `M1_PATCH_SIZE`
- Decrease batch size in training
- Enable gradient checkpointing

**Sensor Connection Issues:**
- Check `BIAS_PATH` and `RAW_PATH` settings
- Verify sensor drivers are installed (Metavision SDK)
- Check `USE_SENSOR` flag (0 for file, 1 for live sensor)

**Named Pipe Communication Errors:**
- Ensure server application is running first
- Check Windows firewall settings
- Verify pipe name matches between client and server

### License

Proprietary - Internal use only

### Contributors

For questions or support, please contact the development team.

---

## Tiếng Việt

### Giới thiệu

**EVS Logic** là backend hiệu suất cao cho hệ thống thị giác máy tính công nghiệp và phát hiện lỗi sản phẩm, sử dụng camera sự kiện (event-based camera). Được xây dựng bằng Python, dự án tận dụng các thư viện mạnh mẽ như **PyTorch**, **OpenCV**, và **NumPy** để xử lý ảnh và suy luận AI.

Kiến trúc của hệ thống được thiết kế theo mô hình client-server. Ứng dụng này đóng vai trò là **client**, thực hiện các tính toán nặng và giao tiếp với một ứng dụng server (giao diện người dùng) thông qua **Windows Named Pipes**.

### Tính năng chính

- **Xử lý thị giác dựa trên sự kiện**: Xử lý realtime dữ liệu từ camera sự kiện (Prophesee sensors)
- **Phát hiện lỗi bằng AI**: Phát hiện bất thường FastFlow cho kiểm soát chất lượng công nghiệp
- **Tăng tốc GPU**: Hỗ trợ CUDA/CuPy cho xử lý ảnh hiệu suất cao
- **Cấu hình linh hoạt**: Hệ thống cấu hình dựa trên biến môi trường
- **Kiến trúc đa luồng**: Xử lý song song hiệu quả với giao tiếp dựa trên hàng đợi
- **Tích hợp phần cứng**: Giao tiếp serial với cảm biến IR, đèn và trigger
- **Công cụ hiệu chỉnh**: Hiệu chỉnh phối cảnh, tốc độ và thông số camera

### Yêu cầu hệ thống

**Hệ điều hành:**
- **Windows** (bắt buộc do sử dụng Windows Named Pipes qua `pywin32`)

**Phần mềm:**
- **Python 3.8+**
- **GPU hỗ trợ CUDA** (khuyến nghị cho tăng tốc GPU)
- Các gói phụ thuộc trong `requirements.txt`
- **PyArmor** (tùy chọn, để mã hóa code): `pip install pyarmor`

**Phần cứng (Tùy chọn):**
- Camera sự kiện (tương thích Prophesee/Metavision)
- Cảm biến IR để phát hiện đối tượng
- Hệ thống đèn điều khiển serial

### Cài đặt

#### 1. Clone Repository

```bash
git clone https://github.com/your-username/evs-logic.git
cd evs-logic
```

#### 2. Tạo môi trường ảo

```bash
python -m venv .venv
.venv\Scripts\activate  # Windows
```

#### 3. Cài đặt các gói phụ thuộc

```bash
pip install -r requirements.txt
```

#### 4. Cấu hình môi trường (`.env`)

Tạo file `.env` từ file mẫu:

```bash
copy example.env .env
```

Chỉnh sửa file `.env` với các đường dẫn và tham số cụ thể của bạn. Các biến quan trọng:

- **Cài đặt cảm biến**: `RAW_PATH`, `BIAS_PATH`, `DELTA_T`, `USE_SENSOR`
- **Hiệu chỉnh**: `INTRINSIC_PATH`, `PERSPECTIVE_PATH`, `SPEED_PATH`
- **Mẫu chấm**: `PATTERN_PATH`, `DOT_PATTERN_PATH`, `PATTERN_COLS`, `PATTERN_ROWS`
- **Mô hình AI**: `M1_WEIGHT_PATH`, `M1_INPUT_SIZE`, `LEARN_METHOD`
- **Xử lý**: `HISTOGRAM_ADD_PIXEL_PARAMS`, `SKIP_FRAME`, `CENTER_HIS_VALUE`

#### 5. Cấu hình phần cứng (`.ini`)

Tạo file cấu hình phần cứng:

```bash
copy example.ini config.ini
```

Cấu hình các cổng serial cho thiết bị phần cứng:

- `[obj_ir]`: Cảm biến IR phát hiện đối tượng
- `[ai_ir]`: Cảm biến IR xử lý AI
- `[lamp_ir]`: Cảm biến IR đèn
- `[lamp]`: Cổng điều khiển đèn chính

### Cấu trúc dự án

```
evs-logic/
├── app/                        # Các module ứng dụng chính
│   ├── acceleration/           # Kernels tăng tốc GPU/CPU
│   ├── ai/                     # Mô hình AI và pipelines
│   │   ├── datasets/          # Dataset loaders
│   │   ├── models/            # FastFlow và các mô hình khác
│   │   └── pipelines/         # Inference và training pipelines
│   ├── config/                # Quản lý cấu hình
│   ├── core/                  # Core data types, constants, loggers
│   ├── event_processing/      # Xử lý camera sự kiện
│   ├── hardware/              # Giao tiếp phần cứng
│   │   ├── event_sensor/     # Giao diện camera sự kiện
│   │   └── serial_devices/   # Bộ điều khiển thiết bị serial
│   ├── pipe/                  # Giao tiếp Named pipe
│   └── utils/                 # Hàm tiện ích
├── flows/                     # Quy trình thực thi
│   ├── settings/             # Scripts hiệu chỉnh
│   ├── tile/                 # Xử lý nhà máy gạch
│   ├── fastflow/             # Training/inference mô hình
│   └── experiments/          # Tính năng thử nghiệm
├── data/                      # Thư mục dữ liệu (không trong repo)
│   ├── dot_pattern/          # Mẫu dot pattern
│   ├── dot_templates/        # Ảnh template matching
│   └── out/                  # Thư mục output
├── .env                       # Cấu hình môi trường
├── config.ini                 # Cấu hình phần cứng
└── requirements.txt           # Phụ thuộc Python
```

### Sử dụng

Đây **không phải là một ứng dụng độc lập**. Nó chạy như một tiến trình nền được khởi chạy bởi ứng dụng server/UI chính.

#### Chạy các quy trình

**Xử lý Histogram (không có phát hiện AI):**
```bash
python flows/tile/ir_histogram.py
```

**Phát hiện IR đầy đủ với AI:**
```bash
python flows/tile/ir_detection.py
```

**Công cụ hiệu chỉnh:**
```bash
# Export cài đặt phối cảnh
python flows/settings/export_perspective_settings_margin.py

# Export hiệu chỉnh tốc độ
python flows/settings/export_speed_settings.py

# Export mẫu chấm
python flows/settings/export_dot_pattern_image.py
```

**Training mô hình:**
```bash
python flows/fastflow/train_cli.py
```

**Inference mô hình:**
```bash
python flows/fastflow/gen_cli.py
```

### Mô tả quy trình

#### `flows/settings/` - Hiệu chỉnh và Cấu hình

- **`export_dot_pattern_image.py`**: Xử lý ảnh mẫu chấm để tạo template tham chiếu
- **`export_perspective_settings_margin.py`**: Tính toán và lưu ma trận biến đổi phối cảnh
- **`export_speed_settings.py`**: Hiệu chỉnh và lưu các thông số liên quan đến tốc độ

#### `flows/tile/` - Xử lý nhà máy gạch

- **`ir_histogram.py`**: Tạo và xử lý histogram từ dữ liệu cảm biến IR
- **`ir_detection.py`**: Pipeline đầy đủ với phát hiện lỗi dựa trên AI

#### `flows/fastflow/` - Training mô hình AI

- **`train_cli.py`**: CLI để training mô hình phát hiện bất thường FastFlow
- **`gen_cli.py`**: CLI để chạy inference với mô hình đã training

#### `flows/pipe/` - Kiểm thử giao tiếp

- **`base_pipe_server.py`**: Server đơn giản để test giao tiếp Named Pipe

### Mã hóa và đóng gói

Dự án bao gồm `run_encrypt.bat` để làm rối code bằng PyArmor:

```bash
run_encrypt.bat
```

Script này sẽ:
1. Tạo thư mục `dist/`
2. Mã hóa code trong `app/` và `flows/` bằng PyArmor
3. Copy các file cần thiết (`.env`, `data/`, v.v.) vào `dist/`
4. Giữ các kernel tính toán (`cpu_kernels.py`, `gpu_kernels.py`) không mã hóa để đảm bảo hiệu suất
5. Tạo bản phân phối sẵn sàng deploy

### Kiến trúc

#### Pipeline xử lý đa luồng

**Luồng chuẩn (với Calibration: `SKIP_CALIBRATION=0`)**

```
Event Camera / RAW File
        ↓
   SensorReader ← (Tín hiệu START/END từ cảm biến IR)
        ↓
   EventQueue
        ↓
HistogramAccumulator
        ↓
  [GIAI ĐOẠN CALIBRATION]
        ↓
  (Thu thập N đối tượng)
        ↓
  (Tính toán thống kê)
        ↓
  (Tự động điều chỉnh tham số)
        ↓
  [GIAI ĐOẠN SẢN XUẤT]
        ↓
  NormalHistogram
        ↓
  ┌─────┴──────┐
  ↓            ↓
Display    AI Inference
Queue      (FastFlow)
  ↓            ↓
UI Show   HeatmapProcessor
             ↓
       DefectDetection
             ↓
       NamedPipe → UI Server
```

**Luồng nhanh (Bỏ qua Calibration: `SKIP_CALIBRATION=1`)**

```
Event Camera / RAW File
        ↓
   SensorReader ← (Tín hiệu START/END từ cảm biến IR)
        ↓
   EventQueue
        ↓
HistogramAccumulator
        ↓
  [BỎ QUA CALIBRATION] ← (Dùng cài đặt có sẵn)
        ↓
  NormalHistogram ← (Xử lý ngay lập tức)
        ↓
  ┌─────┴──────┐
  ↓            ↓
Display    AI Inference
Queue      (FastFlow)
  ↓            ↓
UI Show   HeatmapProcessor
             ↓
       DefectDetection
             ↓
       NamedPipe → UI Server
```

#### So sánh luồng Calibration

| Khía cạnh | SKIP_CALIBRATION=0 | SKIP_CALIBRATION=1 |
|-----------|-------------------|-------------------|
| **Giai đoạn khởi động** | Chờ N đối tượng (`CALIBRATION_OBJ_COUNT`) | Bắt đầu xử lý ngay lập tức |
| **Điều chỉnh tốc độ** | Tự động tính từ dữ liệu thu thập | Dùng cài đặt `SPEED_PATH` có sẵn |
| **Ngưỡng hoạt động** | Tính từ `CALIBRATION_ACTIVITY_THRESHOLD` | Dùng giá trị ngưỡng cố định |
| **Vùng kích hoạt** | Động dựa trên `CALIBRATION_TRIGGER_ZONE_HEIGHT_PX` | Dùng chiều cao vùng tĩnh |
| **Thời gian khởi động** | Chậm hơn (cần giai đoạn calibration) | Nhanh hơn (không chờ calibration) |
| **Trường hợp sử dụng** | Thiết lập lần đầu, sản phẩm mới | Sản xuất với tham số đã biết |

#### Các thành phần chính

- **SensorReader**: Đọc dữ liệu sự kiện từ camera hoặc file RAW, xử lý ROI và bộ lọc
- **HistogramAccumulator**: Chuyển đổi sự kiện thành ảnh histogram với hiệu chỉnh phối cảnh
- **GpuSegmentHistogram**: Phân đoạn ảnh và phát hiện đối tượng tăng tốc GPU
- **AIThread**: Chạy inference FastFlow để phát hiện bất thường với mô hình có thể cấu hình
- **IRListener**: Giám sát cảm biến IR cho tín hiệu trigger đối tượng (START/END)
- **NamedPipeClient**: Gửi kết quả JSON đến ứng dụng UI qua Windows Named Pipes
- **NormalHistogramThread**: Xử lý histogram, áp dụng phân đoạn, đưa vào hàng đợi AI

### Xử lý sự cố

**GPU hết bộ nhớ:**
- Giảm `M1_INPUT_SIZE` và `M1_PATCH_SIZE`
- Giảm batch size trong training
- Bật gradient checkpointing

**Lỗi kết nối cảm biến:**
- Kiểm tra cài đặt `BIAS_PATH` và `RAW_PATH`
- Xác minh driver cảm biến đã cài (Metavision SDK)
- Kiểm tra cờ `USE_SENSOR` (0 cho file, 1 cho sensor trực tiếp)

**Lỗi giao tiếp Named Pipe:**
- Đảm bảo ứng dụng server chạy trước
- Kiểm tra cài đặt Windows firewall
- Xác minh tên pipe khớp giữa client và server

### Giấy phép

Proprietary - Chỉ sử dụng nội bộ

### Đóng góp

Để được hỗ trợ hoặc có câu hỏi, vui lòng liên hệ nhóm phát triển.

---

<!-- Markdown badges -->
[build-badge]: https://img.shields.io/badge/build-passing-brightgreen
[build-link]: #
[license-badge]: https://img.shields.io/badge/license-Proprietary-blue
[license-link]: #
[platform-badge]: https://img.shields.io/badge/platform-Windows-blue
[platform-link]: #
