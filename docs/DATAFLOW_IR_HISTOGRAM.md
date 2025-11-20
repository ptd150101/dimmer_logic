# Data Flow Documentation: IR Histogram Processing

**File**: `flows/tile/ir_histogram.py`

**Purpose**: Process event-based sensor data to create histograms for visualization and export, with optional automatic calibration.

---

## Table of Contents
- [Overview](#overview)
- [System Architecture](#system-architecture)
- [Thread Communication](#thread-communication)
- [Data Flow Diagrams](#data-flow-diagrams)
- [Queue System](#queue-system)
- [Processing Stages](#processing-stages)
- [Calibration Modes](#calibration-modes)
- [Configuration Options](#configuration-options)

---

## Overview

The IR Histogram workflow processes event camera data to generate histogram images. It supports:
- Real-time event processing from Prophesee sensors or RAW files
- Automatic calibration with configurable object counting
- GPU-accelerated histogram segmentation
- Multi-threaded processing pipeline
- IR sensor trigger integration
- Real-time visualization

---

## System Architecture

### Thread Components

```
Main Thread
    ├── EventLoop (UI/Keyboard handling)
    └── Window Management (Sensor + Histogram displays)

Background Threads
    ├── SensorReader (reads events)
    ├── SensorDisplayThread (converts events to frames)
    ├── HistogramAccThread (accumulates histograms)
    ├── NormalHistogramThread (processes & exports)
    └── IRListener (monitors IR sensor)
```

### Queue-Based Communication

```
┌─────────────┐     event_queue      ┌──────────────────┐
│SensorReader │ ──────────────────► │HistogramAccThread│
└─────────────┘                      └──────────────────┘
       │                                      │
       │ display_queue                        │ normal_queue
       ▼                                      ▼
┌──────────────────┐              ┌────────────────────┐
│SensorDisplayThread│              │NormalHistogramThread│
└──────────────────┘              └────────────────────┘
       │                                      │
       │ display_img_queue                    │ display_his_queue
       ▼                                      ▼
┌─────────────┐                    ┌──────────────┐
│Sensor Window│                    │Histogram Window│
└─────────────┘                    └──────────────┘

        ┌──────────────┐  control_queue
        │  IRListener  │ ────────────────► All Threads
        └──────────────┘
```

---

## Data Flow Diagrams

### Complete Data Flow (SKIP_CALIBRATION=0)

```
┌──────────────────────────────────────────────────────────────────┐
│                         INITIALIZATION                            │
└──────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌──────────────────────────────────────────────────────────────────┐
│ 1. Load Configuration                                             │
│    - .env file (paths, parameters)                               │
│    - config.ini (hardware ports)                                 │
│    - Intrinsic settings (camera calibration)                     │
│    - Perspective settings (transformation matrix)                │
│    - Speed settings (pixel/time mapping)                         │
└──────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌──────────────────────────────────────────────────────────────────┐
│ 2. Create Queues                                                  │
│    - control_queue: Queue()                                      │
│    - event_queue: PriorityQueue(maxsize=1000)                   │
│    - display_queue: Queue(maxsize=5)                            │
│    - display_img_queue: Queue(maxsize=3)                        │
│    - normal_queue: Queue()                                       │
│    - display_his_queue: Queue()                                  │
└──────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌──────────────────────────────────────────────────────────────────┐
│ 3. Initialize Threads                                             │
│    - SensorReader                                                │
│    - SensorDisplayThread                                         │
│    - HistogramAccThread                                          │
│    - NormalHistogramThread                                       │
│    - IRListener                                                  │
└──────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌──────────────────────────────────────────────────────────────────┐
│                         RUNTIME PROCESSING                        │
└──────────────────────────────────────────────────────────────────┘
                              │
            ┌─────────────────┴─────────────────┐
            │                                   │
            ▼                                   ▼
┌────────────────────────┐          ┌────────────────────────┐
│   SENSOR DATA PATH     │          │    IR TRIGGER PATH     │
└────────────────────────┘          └────────────────────────┘
            │                                   │
            ▼                                   ▼
┌──────────────────────────────┐    ┌────────────────────────┐
│ Event Camera / RAW File      │    │ IR Sensor (Serial)     │
│ - Prophesee sensor           │    │ - Object detection     │
│ - Pre-recorded .raw file     │    │ - START signal         │
└──────────────────────────────┘    │ - END signal           │
            │                        └────────────────────────┘
            │                                   │
            ▼                                   │
┌──────────────────────────────┐              │
│ SensorReader Thread          │              │
│ - Read events                │              │
│ - Apply bias correction      │              │
│ - Apply ROI filter           │              │
│ - Apply event filter         │              │
│   (STC/Trail if enabled)     │              │
│ - Accumulate over DELTA_T    │              │
└──────────────────────────────┘              │
            │                                   │
            ├───────────┬──────────────────────┼────────────┐
            │           │                      │            │
            ▼           ▼                      ▼            │
    event_queue   display_queue         control_queue      │
    (Priority)    (Events for           (IR commands)      │
                   visualization)                           │
            │           │                      │            │
            │           ▼                      │            │
            │   ┌──────────────────┐          │            │
            │   │SensorDisplayThread│         │            │
            │   │ - Skip N frames   │         │            │
            │   │ - Create frame    │         │            │
            │   │ - Apply ON/OFF    │         │            │
            │   │   pixel values    │         │            │
            │   └──────────────────┘          │            │
            │           │                      │            │
            │           ▼                      │            │
            │   display_img_queue             │            │
            │           │                      │            │
            │           ▼                      │            │
            │   ┌──────────────┐              │            │
            │   │Sensor Window │              │            │
            │   │ (Real-time   │              │            │
            │   │  display)    │              │            │
            │   └──────────────┘              │            │
            │                                  │            │
            ▼                                  ▼            │
┌──────────────────────────────┐   ┌────────────────────┐ │
│ HistogramAccumulator Thread  │◄──│ Control Queue      │ │
│                              │   │ - obj_id           │ │
│ Wait for IR START signal     │   │ - command (START/  │ │
│          │                   │   │   END)             │ │
│          ▼                   │   │ - timestamp        │ │
│ Receive (obj_id, START, ts)  │   └────────────────────┘ │
│          │                   │                           │
│          ▼                   │                           │
│ ┌──────────────────────────┐│                           │
│ │ CALIBRATION MODE?        ││                           │
│ │ (SKIP_CALIBRATION=0)     ││                           │
│ └──────────────────────────┘│                           │
│     │              │         │                           │
│     │ YES          │ NO      │                           │
│     │              │         │                           │
│     ▼              ▼         │                           │
│ ┌──────────┐  ┌──────────┐ │                           │
│ │CALIBRATE │  │ USE      │ │                           │
│ │ PHASE    │  │ PREDEFINED│ │                          │
│ └──────────┘  │ SETTINGS │ │                           │
│     │          └──────────┘ │                           │
│     │              │         │                           │
│     ▼              │         │                           │
│ Collect events     │         │                           │
│ until END signal   │         │                           │
│     │              │         │                           │
│     ▼              │         │                           │
│ Store object data  │         │                           │
│ (histogram, stats) │         │                           │
│     │              │         │                           │
│     ▼              │         │                           │
│ Count objects      │         │                           │
│     │              │         │                           │
│     ▼              │         │                           │
│ Reached N objects? │         │                           │
│ (CALIBRATION_OBJ_  │         │                           │
│  COUNT)            │         │                           │
│     │              │         │                           │
│     │ NO           │ YES     │                           │
│     │              │         │                           │
│     └──────┐       ▼         │                           │
│            │ Calculate:      │                           │
│            │ - Activity      │                           │
│            │   threshold     │                           │
│            │ - Trigger zone  │                           │
│            │ - Speed params  │                           │
│            │       │         │                           │
│            │       ▼         │                           │
│            │ Update settings │                           │
│            │       │         │                           │
│            └───────┼─────────┤                           │
│                    │         │                           │
│                    ▼         │                           │
│            ┌──────────────┐ │                           │
│            │ PRODUCTION   │ │                           │
│            │ MODE         │ │                           │
│            └──────────────┘ │                           │
│                    │         │                           │
│                    ▼         │                           │
│ Process each object:        │                           │
│ 1. Read events from queue   │                           │
│ 2. Apply intrinsic calib    │                           │
│ 3. Undistort coordinates    │                           │
│ 4. Apply perspective warp   │                           │
│ 5. Add speed correction     │                           │
│ 6. Build histogram image    │                           │
│ 7. Apply height limits      │                           │
│          │                  │                           │
│          ▼                  │                           │
│    normal_queue             │                           │
│          │                  │                           │
└──────────┼──────────────────┘                           │
           │                                               │
           ▼                                               │
┌──────────────────────────────┐                          │
│ NormalHistogramThread        │                          │
│                              │                          │
│ Receive histogram data       │                          │
│          │                   │                          │
│          ▼                   │                          │
│ Apply normalization          │                          │
│ (HISTOGRAM_ZERO value)       │                          │
│          │                   │                          │
│          ▼                   │                          │
│ GPU Segmentation             │                          │
│ (GpuSegmentHistogram)        │                          │
│ - Apply thresholds           │                          │
│ - Morphological operations   │                          │
│ - Contour detection          │                          │
│ - Filter by area             │                          │
│          │                   │                          │
│          ▼                   │                          │
│ Create visualization         │                          │
│ - Resize for display         │                          │
│ - Draw bounding boxes        │                          │
│ - Add object metadata        │                          │
│          │                   │                          │
│          ├────────┬──────────┤                          │
│          │        │          │                          │
│          ▼        ▼          │                          │
│   display_his  EXPORT_DIR    │                          │
│     _queue    (if enabled)   │                          │
│          │        │          │                          │
└──────────┼────────┼──────────┘                          │
           │        │                                      │
           ▼        ▼                                      │
    ┌──────────┐ ┌────────────┐                          │
    │Histogram │ │Save to disk│                          │
    │ Window   │ │- Timestamp │                          │
    │(Display) │ │- Object ID │                          │
    └──────────┘ │- Histogram │                          │
                  │  image     │                          │
                  └────────────┘                          │
                                                          │
                              ┌───────────────────────────┘
                              │
                              ▼
                    ┌────────────────────┐
                    │  IRListener Thread │
                    │                    │
                    │ Monitor Serial Port│
                    │          │         │
                    │          ▼         │
                    │ Detect IR signal   │
                    │          │         │
                    │          ▼         │
                    │ Validate duration  │
                    │ (MIN/MAX check)    │
                    │          │         │
                    │          ▼         │
                    │ Generate obj_id    │
                    │          │         │
                    │          ▼         │
                    │ Put to control_    │
                    │ queue with command │
                    │ (START or END)     │
                    └────────────────────┘
                              │
                              ▼
                        control_queue

┌──────────────────────────────────────────────────────────────────┐
│                         SHUTDOWN SEQUENCE                         │
└──────────────────────────────────────────────────────────────────┘
                              │
                              ▼
        User presses ESC/Q or Window Close
                              │
                              ▼
┌──────────────────────────────────────────────────────────────────┐
│ 1. Stop SensorReader                                              │
│    - Join with timeout (10s)                                     │
└──────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌──────────────────────────────────────────────────────────────────┐
│ 2. Stop SensorDisplayThread                                       │
│    - Join with timeout (10s)                                     │
└──────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌──────────────────────────────────────────────────────────────────┐
│ 3. Stop HistogramAccThread                                        │
│    - Join (wait for completion)                                  │
└──────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌──────────────────────────────────────────────────────────────────┐
│ 4. Stop NormalHistogramThread                                     │
│    - Join (wait for completion)                                  │
└──────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌──────────────────────────────────────────────────────────────────┐
│ 5. Cleanup GPU Resources                                          │
│    - CUDA synchronize                                            │
│    - Free CuPy memory pools                                      │
│    - Free pinned memory                                          │
└──────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌──────────────────────────────────────────────────────────────────┐
│ 6. Log Final Queue States                                        │
│    - Report remaining items in all queues                        │
└──────────────────────────────────────────────────────────────────┘
                              │
                              ▼
                          Exit Program
```

### Simplified Flow Comparison

#### Flow A: With Calibration (SKIP_CALIBRATION=0)

```
START
  │
  ▼
IR START Signal (Object 1)
  │
  ▼
Collect Events
  │
  ▼
IR END Signal
  │
  ▼
Store Object 1 Data
  │
  ▼
Count < N? ───YES──► Wait for next object
  │
  NO
  ▼
Calculate Calibration Parameters
  │
  ▼
Update System Settings
  │
  ▼
[PRODUCTION MODE]
  │
  ▼
IR START Signal (Object N+1)
  │
  ▼
Collect Events
  │
  ▼
Process with Calibrated Settings
  │
  ▼
Generate Histogram
  │
  ▼
Segment & Display
  │
  ▼
Export (if enabled)
  │
  ▼
Wait for next object
```

#### Flow B: Skip Calibration (SKIP_CALIBRATION=1)

```
START
  │
  ▼
Load Predefined Settings
  │
  ▼
[IMMEDIATE PRODUCTION MODE]
  │
  ▼
IR START Signal (Object 1)
  │
  ▼
Collect Events
  │
  ▼
Process with Predefined Settings
  │
  ▼
Generate Histogram
  │
  ▼
Segment & Display
  │
  ▼
Export (if enabled)
  │
  ▼
Wait for next object
```

---

## Queue System

### Queue Types and Purposes

| Queue Name | Type | Max Size | Producer | Consumer | Data Type |
|------------|------|----------|----------|----------|-----------|
| `control_queue` | Queue | ∞ | IRListener, Keyboard | SensorReader, HistogramAcc | `(obj_id: int, command: IRCommand, timestamp: int)` |
| `event_queue` | PriorityQueue | 1000 | SensorReader | HistogramAccThread | `(priority: int, events: np.ndarray)` |
| `display_queue` | Queue | 5 | SensorReader | SensorDisplayThread | `(events: np.ndarray, skip: bool)` |
| `display_img_queue` | Queue | 3 | SensorDisplayThread | Main (UI) | `np.ndarray (grayscale image)` |
| `normal_queue` | Queue | ∞ | HistogramAccThread | NormalHistogramThread | `(obj_id, histogram, metadata)` |
| `display_his_queue` | Queue | ∞ | NormalHistogramThread | Main (UI) | `np.ndarray (BGR image)` |

### Queue Flow Timeline

```
Time ─────────────────────────────────────────────────────────►

t0: IR START
    │
    ├─► control_queue.put((obj_id=1, START, t0))
    │
t1: Events arrive
    │
    ├─► event_queue.put((priority, events))
    ├─► display_queue.put((events, skip=False))
    │
t2: Display processing
    │
    ├─► display_img_queue.put(frame)
    │
t3: IR END
    │
    ├─► control_queue.put((obj_id=1, END, t3))
    │
t4: Histogram ready
    │
    ├─► normal_queue.put((obj_id, histogram, metadata))
    │
t5: Segmentation complete
    │
    └─► display_his_queue.put(visualized_image)
```

---

## Processing Stages

### Stage 1: Event Reading (SensorReader)

**Input**:
- Event camera stream OR RAW file
- Control signals from `control_queue`

**Processing**:
```python
while running:
    # Read events accumulated over DELTA_T microseconds
    events = camera.get_events(delta_t=DELTA_T)

    # Apply bias correction (if BIAS_PATH provided)
    if bias_correction:
        events = apply_bias(events)

    # Apply ROI filter (if I_ROI provided)
    if roi_filter:
        events = filter_roi(events, roi_bounds)

    # Apply event filter (STC/Trail)
    if SENSOR_FILTER == 1:  # STC
        events = stc_filter(events, threshold=SENSOR_FILTER_THRESHOLD)
    elif SENSOR_FILTER == 2:  # Trail
        events = trail_filter(events, threshold=SENSOR_FILTER_THRESHOLD)

    # Priority queue: timestamp as priority
    priority = events['t'].min()
    event_queue.put((priority, events))

    # Also send to display (every Nth event)
    display_queue.put((events, skip_flag))
```

**Output**:
- `event_queue`: Prioritized events for histogram
- `display_queue`: Events for real-time visualization

**Event Structure**:
```python
Event = {
    'x': int,        # X coordinate (0 to width-1)
    'y': int,        # Y coordinate (0 to height-1)
    'p': int,        # Polarity (0=OFF, 1=ON)
    't': int,        # Timestamp (microseconds)
}
```

---

### Stage 2: Display Processing (SensorDisplayThread)

**Input**: `display_queue`

**Processing**:
```python
# Initialize frame
frame = np.full((height, width), CENTER_HIS_VALUE, dtype=np.uint8)
frame_count = 0

while running:
    events, skip = display_queue.get()

    if skip or (frame_count < SKIP_FRAME):
        frame_count += 1
        continue

    # Apply events to frame
    for event in events:
        if event['p'] == 1:  # ON event
            frame[event['y'], event['x']] += ON_EVENT_HIS_VALUE
        else:  # OFF event
            frame[event['y'], event['x']] -= OFF_EVENT_HIS_VALUE

    # Clip to valid range
    frame = np.clip(frame, 0, 255)

    display_img_queue.put(frame.copy())
```

**Output**: `display_img_queue` (grayscale images for sensor window)

---

### Stage 3: Histogram Accumulation (HistogramAccThread)

**Input**:
- `event_queue`: Events to process
- `control_queue`: IR START/END signals

**State Machine**:

```
        ┌──────────┐
        │   IDLE   │
        └──────────┘
             │
             │ IR START received
             ▼
        ┌──────────┐
        │COLLECTING│◄───┐
        └──────────┘    │
             │          │
             │ Events   │
             │ arrive   │
             │          │
             └──────────┘
             │
             │ IR END received
             ▼
     ┌────────────────┐
     │  CALIBRATION?  │
     └────────────────┘
          │        │
     YES  │        │ NO
          ▼        ▼
    ┌─────────┐ ┌────────┐
    │ CALIBR. │ │PROCESS │
    │  MODE   │ │  MODE  │
    └─────────┘ └────────┘
          │          │
          ▼          │
    Count objects    │
          │          │
          ▼          │
    N reached?       │
      NO │  YES      │
         │   │       │
         └───┼───────┤
             │       │
             ▼       ▼
        Calculate  Process
        settings   histogram
             │       │
             └───┬───┘
                 │
                 ▼
           normal_queue
                 │
                 ▼
              ┌──────┐
              │ IDLE │
              └──────┘
```

**Calibration Mode Processing**:
```python
if SKIP_CALIBRATION == 0:
    calibration_objects = []

    while len(calibration_objects) < CALIBRATION_OBJ_COUNT:
        # Collect object
        obj_data = collect_object_histogram()

        # Calculate metrics
        activity = calculate_activity(obj_data)
        if activity > CALIBRATION_ACTIVITY_THRESHOLD:
            calibration_objects.append(obj_data)

        # Log progress
        print(f"Calibration: {len(calibration_objects)}/{CALIBRATION_OBJ_COUNT}")

    # Calculate calibration parameters
    avg_activity = mean([obj.activity for obj in calibration_objects])
    trigger_zone = calculate_trigger_zone(calibration_objects)
    speed_correction = calculate_speed_correction(calibration_objects)

    # Update system settings
    update_settings({
        'activity_threshold': avg_activity,
        'trigger_zone_height': trigger_zone,
        'speed_params': speed_correction
    })

    print("Calibration complete! Entering production mode.")
```

**Histogram Building**:
```python
def build_histogram(events, obj_id, start_time, end_time):
    # Initialize histogram
    histogram = np.full(
        (perspective_height, perspective_width),
        CENTER_HIS_VALUE,
        dtype=np.uint8
    )

    # Filter events by time
    mask = (events['t'] >= start_time) & (events['t'] <= end_time)
    obj_events = events[mask]

    for event in obj_events:
        # Apply intrinsic calibration (undistortion)
        x_undist, y_undist = intrinsic.undistort(event['x'], event['y'])

        # Apply perspective transformation
        x_warp, y_warp = perspective.warp(x_undist, y_undist)

        # Apply speed correction
        y_corrected = y_warp + speed.correct(
            event['t'] - start_time,
            HISTOGRAM_ADD_PIXEL_PARAMS
        )

        # Bounds check
        if not (0 <= x_warp < perspective_width and
                0 <= y_corrected < HIS_MAX_HEIGHT):
            continue

        # Add to histogram
        if event['p'] == 1:  # ON
            histogram[int(y_corrected), int(x_warp)] += ON_EVENT_HIS_VALUE
        else:  # OFF
            histogram[int(y_corrected), int(x_warp)] -= OFF_EVENT_HIS_VALUE

    # Clip height
    histogram = histogram[:HIS_MAX_HEIGHT, :]

    # Clip values
    histogram = np.clip(histogram, 0, 255)

    return histogram
```

**Output**: `normal_queue` with `(obj_id, histogram, metadata)`

**Metadata Structure**:
```python
metadata = {
    'obj_id': int,
    'start_time': int,  # microseconds
    'end_time': int,
    'duration_ms': float,
    'event_count': int,
    'width': int,
    'height': int,
    'is_calibration': bool,
}
```

---

### Stage 4: Segmentation & Export (NormalHistogramThread)

**Input**: `normal_queue`

**Processing Pipeline**:
```python
while running:
    obj_id, histogram, metadata = normal_queue.get()

    # 1. Normalize histogram
    if HISTOGRAM_ZERO == 1:
        histogram[histogram == CENTER_HIS_VALUE] = 0

    # 2. GPU Segmentation
    segments = gpu_segment_histogram(
        histogram,
        low_thresh=MASK_IMG_THRESH_1,
        high_thresh=MASK_IMG_THRESH_2,
        min_area=MASK_MINIMAL_AREA,
        closing_kernel_size=5
    )

    # 3. Create visualization
    vis_image = create_visualization(
        histogram,
        segments,
        show_width=SHOW_HIS_IMAGE_WINDOW[0],
        show_height=SHOW_HIS_IMAGE_WINDOW[1]
    )

    # 4. Export to disk (if enabled)
    if EXPORT_DIR:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"{EXPORT_DIR}/obj_{obj_id}_{timestamp}.png"
        cv2.imwrite(filename, histogram)

    # 5. Send to display
    display_his_queue.put(vis_image)
```

**GPU Segmentation Details**:
```python
def gpu_segment_histogram(histogram, low_thresh, high_thresh, min_area, kernel_size):
    import cupy as cp

    # Transfer to GPU
    gpu_hist = cp.asarray(histogram)

    # Gaussian blur
    blurred = gaussian_blur_gpu(gpu_hist, kernel_size)

    # Double threshold
    mask1 = (blurred > low_thresh).astype(cp.uint8)
    mask2 = (blurred > high_thresh).astype(cp.uint8)

    # Morphological closing
    kernel = cp.ones((kernel_size, kernel_size), dtype=cp.uint8)
    closed = morphology_close_gpu(mask2, kernel)

    # Transfer back to CPU for contour detection
    closed_cpu = cp.asnumpy(closed)

    # Find contours
    contours, _ = cv2.findContours(
        closed_cpu,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    # Filter by area
    valid_contours = [
        cnt for cnt in contours
        if cv2.contourArea(cnt) >= min_area
    ]

    return valid_contours
```

**Visualization Creation**:
```python
def create_visualization(histogram, segments, show_width, show_height):
    # Convert grayscale to BGR
    vis = cv2.cvtColor(histogram, cv2.COLOR_GRAY2BGR)

    # Draw bounding boxes for each segment
    for contour in segments:
        x, y, w, h = cv2.boundingRect(contour)
        cv2.rectangle(vis, (x, y), (x+w, y+h), (0, 255, 0), 2)

        # Add area text
        area = cv2.contourArea(contour)
        cv2.putText(
            vis,
            f"Area: {int(area)}",
            (x, y-10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 0),
            1
        )

    # Resize for display
    vis_resized = cv2.resize(
        vis,
        (show_width, show_height),
        interpolation=cv2.INTER_LINEAR
    )

    return vis_resized
```

**Output**:
- `display_his_queue`: Visualization for histogram window
- Disk files (if `EXPORT_DIR` is set)

---

## Calibration Modes

### Mode A: Auto Calibration (SKIP_CALIBRATION=0)

**Purpose**: Automatically determine optimal processing parameters

**Process**:
1. Collect N objects (`CALIBRATION_OBJ_COUNT`)
2. Analyze each object for:
   - Event activity distribution
   - Trigger zone positioning
   - Speed variations
3. Calculate statistical averages
4. Update system parameters
5. Switch to production mode

**When to Use**:
- First-time setup
- New product types
- Changed conveyor speed
- Different camera positions

**Parameters Used**:
```
SKIP_CALIBRATION=0
CALIBRATION_OBJ_COUNT=10          # Objects needed
CALIBRATION_ACTIVITY_THRESHOLD=1000  # Minimum activity
CALIBRATION_TRIGGER_ZONE_HEIGHT_PX=100  # Trigger zone size
```

**Calculated Values**:
- Activity threshold (for valid object detection)
- Trigger zone height (optimal detection zone)
- Speed correction factors (compensate for motion)

**Example Timeline**:
```
t=0s    Start system
t=1s    IR START (Object 1) → Collect
t=3s    IR END (Object 1) → Store, count=1
t=5s    IR START (Object 2) → Collect
t=7s    IR END (Object 2) → Store, count=2
...
t=29s   IR END (Object 10) → Store, count=10
t=30s   Calculate calibration parameters
t=31s   Production mode ready
t=32s   IR START (Object 11) → Process with calibrated settings
```

---

### Mode B: Skip Calibration (SKIP_CALIBRATION=1)

**Purpose**: Immediately start processing with predefined settings

**Process**:
1. Load settings from configuration files
2. Start production mode immediately
3. Process all objects with fixed parameters

**When to Use**:
- Production environment
- Settings already optimized
- Repeatable product characteristics
- Time-critical operations

**Parameters Used**:
```
SKIP_CALIBRATION=1
PERSPECTIVE_PATH=path/to/perspective.json  # Must be valid
SPEED_PATH=path/to/speed.json              # Must be valid
```

**Required Files**:
- `INTRINSIC_PATH`: Camera calibration matrix
- `PERSPECTIVE_PATH`: Transformation matrix
- `SPEED_PATH`: Speed correction parameters

**Example Timeline**:
```
t=0s    Start system
t=0s    Load predefined settings
t=0s    Production mode ready (immediate)
t=1s    IR START (Object 1) → Process immediately
t=3s    IR END (Object 1) → Export result
t=5s    IR START (Object 2) → Process immediately
...
```

---

## Configuration Options

### Essential Settings

#### Sensor Configuration
```bash
# Use live sensor (1) or RAW file (0)
USE_SENSOR=1

# RAW file path (if USE_SENSOR=0)
RAW_PATH=C:\Data\recording.raw

# Bias calibration file
BIAS_PATH=C:\Data\recording.bias

# Event accumulation time (microseconds)
DELTA_T=8000

# Region of interest (format: WIDTHxHEIGHT-X0xY0)
I_ROI=300x300-900x500

# Event filter (0=None, 1=STC, 2=Trail)
SENSOR_FILTER=1
SENSOR_FILTER_THRESHOLD=6000
```

#### Calibration Files
```bash
# Camera intrinsic parameters
INTRINSIC_PATH=C:\Data\intrinsics.json

# Perspective transformation
PERSPECTIVE_PATH=C:\Data\perspective.json

# Speed calibration
SPEED_PATH=C:\Data\speed.json
```

#### Histogram Processing
```bash
# Pixel values for events
ON_EVENT_HIS_VALUE=5
OFF_EVENT_HIS_VALUE=5
CENTER_HIS_VALUE=128

# Speed correction factor
HISTOGRAM_ADD_PIXEL_PARAMS=1.0

# Maximum histogram height
HIS_MAX_HEIGHT=1200

# Skip initial frames
SKIP_FRAME=20

# Zero value handling
HISTOGRAM_ZERO=1
```

#### Segmentation
```bash
# Segmentation method (0=Refined, 1=Segment)
SEGMENT_METHOD=0

# Refined method thresholds
MASK_IMG_THRESH_1=100
MASK_IMG_THRESH_2=200
MASK_MINIMAL_AREA=500
```

#### Calibration Control
```bash
# Skip auto-calibration
SKIP_CALIBRATION=1

# Number of objects for calibration
CALIBRATION_OBJ_COUNT=10

# Activity threshold
CALIBRATION_ACTIVITY_THRESHOLD=1000

# Trigger zone height
CALIBRATION_TRIGGER_ZONE_HEIGHT_PX=100
```

#### IR Sensor
```bash
# Valid object duration range (milliseconds)
MIN_IR_OBJ_DURATION_MS=100
MAX_IR_OBJ_DURATION_MS=5000

# Timing parameters
IR_POV_DIFF_MS=50
STOP_DELAY_MS=100
```

#### Display & Export
```bash
# Window sizes (WIDTHxHEIGHT)
SHOW_IMAGE_WINDOW=800x600
SHOW_HIS_IMAGE_WINDOW=800x600

# Export directory for histograms
EXPORT_DIR=C:\Data\output
```

### Hardware Configuration (config.ini)

```ini
[obj_ir]
port=COM3
baudrate=9600
```

---

## Keyboard Controls

| Key | Action |
|-----|--------|
| `S` | Manually trigger START (toggle recording on/off) |
| `ESC` or `Q` | Quit application |

**Manual Trigger Behavior**:
```python
recording = False
current_obj_id = 0

if key == 'S':
    if recording:
        # End recording
        recording = False
        control_queue.put((current_obj_id, IRCommand.END, timestamp))
    else:
        # Start recording
        recording = True
        current_obj_id += 1
        control_queue.put((current_obj_id, IRCommand.START, timestamp))
```

---

## Error Handling

### Sensor Connection Errors
```python
try:
    sensor = SensorReader(config)
except Exception as e:
    logger.error(f"Sensor initialization failed: {e}")
    # Check: USE_SENSOR, RAW_PATH, BIAS_PATH
    sys.exit(1)
```

### Queue Overflow
```python
try:
    event_queue.put((priority, events), timeout=1.0)
except queue.Full:
    logger.warning("Event queue full, dropping events")
    dropped_event_count += 1
```

### GPU Memory Issues
```python
def cleanup_gpu_resources():
    try:
        import cupy as cp
        from numba import cuda

        cuda.synchronize()
        cp.get_default_memory_pool().free_all_blocks()

        if hasattr(cp, 'get_default_pinned_memory_pool'):
            cp.get_default_pinned_memory_pool().free_all_blocks()
    except Exception as e:
        logger.error(f"GPU cleanup error: {e}")
```

### File Export Errors
```python
if EXPORT_DIR:
    try:
        os.makedirs(EXPORT_DIR, exist_ok=True)
        cv2.imwrite(filepath, histogram)
    except Exception as e:
        logger.error(f"Export failed: {e}")
        # Continue processing, don't crash
```

---

## Performance Considerations

### Queue Sizing
- `event_queue`: PriorityQueue(1000) - Prevents memory overflow
- `display_queue`: Queue(5) - Limits display backlog
- `display_img_queue`: Queue(3) - Real-time display only

### GPU Optimization
- Batch processing when possible
- Free memory pools after each object
- Synchronize CUDA operations during shutdown

### Thread Priorities
1. SensorReader (highest) - Don't miss events
2. HistogramAccThread - Process in order
3. NormalHistogramThread - Can buffer
4. Display threads (lowest) - Visual only

### Memory Management
```python
# Clear histogram after processing
histogram = None

# Force garbage collection for large objects
import gc
gc.collect()

# GPU memory cleanup
cp.get_default_memory_pool().free_all_blocks()
```

---

## Debugging

### Enable Debug Logging
```bash
DEBUG=1
```

### Check Queue States
```python
logger.info(f"Event Queue: {event_queue.qsize()}")
logger.info(f"Display Queue: {display_queue.qsize()}")
logger.info(f"Normal Queue: {normal_queue.qsize()}")
```

### Monitor Thread Status
```python
logger.info(f"SensorReader alive: {sensor_reader.is_alive()}")
logger.info(f"HistogramAcc alive: {his_thread.is_alive()}")
```

### Verify Calibration
```python
if SKIP_CALIBRATION == 0:
    logger.info(f"Calibration mode: Collecting {CALIBRATION_OBJ_COUNT} objects")
else:
    logger.info(f"Production mode: Using predefined settings")
```

---

## Common Issues and Solutions

### Issue 1: No Histogram Displayed

**Symptoms**: Sensor window shows events, but histogram window is black

**Possible Causes**:
- IR sensor not triggering
- `SKIP_CALIBRATION=0` and not enough calibration objects
- Queue overflow

**Solutions**:
1. Check IR sensor connection (config.ini)
2. Use keyboard 'S' to manually trigger
3. Set `SKIP_CALIBRATION=1` for testing
4. Check logs for queue errors

---

### Issue 2: Incorrect Perspective

**Symptoms**: Histogram looks distorted or stretched

**Possible Causes**:
- Invalid `PERSPECTIVE_PATH`
- Incorrect speed calibration
- Wrong `HISTOGRAM_ADD_PIXEL_PARAMS`

**Solutions**:
1. Re-run perspective calibration script
2. Verify `PERSPECTIVE_PATH` points to correct file
3. Adjust `HISTOGRAM_ADD_PIXEL_PARAMS` (try 0.8-1.2)

---

### Issue 3: Segmentation Not Working

**Symptoms**: No bounding boxes on histogram

**Possible Causes**:
- Thresholds too high
- Objects too small (below `MASK_MINIMAL_AREA`)
- Low contrast histogram

**Solutions**:
1. Lower `MASK_IMG_THRESH_1` and `MASK_IMG_THRESH_2`
2. Reduce `MASK_MINIMAL_AREA`
3. Increase `ON_EVENT_HIS_VALUE` for more contrast

---

## File Outputs

### Exported Histogram Files

**Format**: PNG image
**Location**: `EXPORT_DIR`
**Naming**: `obj_{obj_id}_{timestamp}.png`
**Example**: `obj_42_20251015_143052.png`

**File Structure**:
```
EXPORT_DIR/
├── obj_1_20251015_140001.png
├── obj_2_20251015_140005.png
├── obj_3_20251015_140010.png
...
```

---

## References

### Related Files
- `app/event_processing/sensor_reader.py` - Event reading logic
- `app/event_processing/histogram_processor.py` - Histogram accumulation
- `app/event_processing/normal_histogram_processor.py` - Processing and export
- `app/ai/pipelines/cut_processor.py` - GPU segmentation
- `app/config/app.py` - Configuration loading

### Related Documentation
- `README.md` - Project overview
- `example.env` - Configuration template
- `example.ini` - Hardware configuration template

---

**Last Updated**: 2025-10-15
**Version**: 1.0
**Author**: EVS Logic Development Team
