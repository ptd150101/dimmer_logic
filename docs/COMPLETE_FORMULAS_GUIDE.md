# Complete Formulas Guide: EVS Logic System

**Comprehensive Technical Reference**

This document synthesizes all mathematical formulas, algorithms, and processing logic from the EVS Logic event-based vision system into a single, intuitive reference guide.

---

## Table of Contents

1. [System Overview](#system-overview)
2. [Core Mathematical Foundations](#core-mathematical-foundations)
3. [Event Processing Pipeline](#event-processing-pipeline)
4. [Time and Space Conversions](#time-and-space-conversions)
5. [Circular Buffer Mathematics](#circular-buffer-mathematics)
6. [Histogram Cutting Algorithm](#histogram-cutting-algorithm)
7. [Calibration Formulas](#calibration-formulas)
8. [GPU Acceleration Kernels](#gpu-acceleration-kernels)
9. [Complete Parameter Reference](#complete-parameter-reference)
10. [Practical Examples](#practical-examples)

---

## System Overview

### What the System Does

The EVS Logic system processes event-based camera data from moving objects on a conveyor belt to detect defects. Here's the complete flow:

```
Physical World → Events → Histogram → Segmentation → AI Detection → Results
```

**Key Components:**
- **Event Camera**: Captures asynchronous pixel changes (events)
- **IR Sensor**: Detects object start/end on conveyor
- **Circular Buffer**: Accumulates events into scrolling histogram
- **GPU Processing**: Real-time histogram building and segmentation
- **AI Model**: FastFlow anomaly detection for defect identification

---

## Core Mathematical Foundations

### 1. Event Data Structure

Every event from the camera has four components:

```
Event = (x, y, t, p)

where:
  x ∈ [0, width)    : Horizontal pixel coordinate (integer)
  y ∈ [0, height)   : Vertical pixel coordinate (integer)
  t ∈ ℤ⁺            : Timestamp in microseconds (μs)
  p ∈ {0, 1}        : Polarity (0 = OFF/darker, 1 = ON/brighter)
```

**Example Event:**
```python
Event = {
    'x': 640,           # Center of 1280px width
    'y': 360,           # Center of 720px height
    't': 1234567890,    # Microseconds since system start
    'p': 1              # ON event (brightness increased)
}
```

### 2. Coordinate System Transformations

Events undergo a series of transformations before being added to the histogram:

```
Raw Event → Intrinsic Correction → Perspective Warp → Motion Compensation → Histogram
(x, y)       (x_undist, y_undist)    (x_warp, y_warp)   (x_final, y_final)     H[y, x]
```

#### Step 1: Intrinsic Correction (Camera Calibration)

Removes lens distortion using camera calibration parameters.

**Input:** Raw event coordinates `(x, y)`

**Formula:**
```
x_undist, y_undist = intrinsic_undistort(x, y)

Using camera matrix K and distortion coefficients D:
  K = [fx  0  cx]
      [0  fy  cy]
      [0   0   1]

  D = [k1, k2, p1, p2, k3]
```

**Implementation:** Uses OpenCV's `cv2.undistortPoints()` or pre-computed lookup table (LUT)

#### Step 2: Perspective Transformation

Corrects for camera viewing angle to create a top-down view.

**Input:** Undistorted coordinates `(x_undist, y_undist)`

**Formula:**
```
[x_warp]     [h11  h12  h13]   [x_undist]
[y_warp] = M·[h21  h22  h23] · [y_undist]
[  w   ]     [h31  h32  h33]   [   1    ]

x_final = x_warp / w
y_final = y_warp / w

where M is the 3×3 perspective transformation matrix
```

**Implementation:** Pre-computed as lookup table for speed

#### Step 3: Motion Compensation

Adjusts for conveyor belt movement between event time and current time.

**Input:** Warped coordinates `(x_warp, y_warp)`, event timestamp `t`

**Formula:**
```
Δt = t_current - t_event

y_compensated = y_warp - (correction_speed_params × Δt) / time_μs_per_pixel

x_compensated = x_warp  (X coordinate unchanged)
```

**Key Parameters:**
- `time_μs_per_pixel`: How many microseconds for conveyor to move 1 pixel
- `correction_speed_params`: Fine-tuning factor (typically ≈ 1.0)

**Example:**
```
Given:
  t_event = 1,000,000 μs
  t_current = 1,100,000 μs
  time_μs_per_pixel = 1,000 μs/px
  correction_speed_params = 1.0
  y_warp = 500 px

Calculate:
  Δt = 1,100,000 - 1,000,000 = 100,000 μs
  y_compensated = 500 - (1.0 × 100,000) / 1,000
                = 500 - 100
                = 400 px

Interpretation: In the 100ms since the event occurred, the conveyor
moved 100 pixels downward, so we shift the event position upward by 100px
```

---

## Time and Space Conversions

### The Fundamental Speed Equation

This is the core equation that converts time to spatial distance:

```
Δy_px = (correction_speed_params × Δt_μs) / time_μs_per_pixel
```

**Where:**
- `Δy_px` = Distance traveled in pixels (vertical direction)
- `Δt_μs` = Time elapsed in microseconds
- `time_μs_per_pixel` = Calibration constant (time for 1 pixel movement)
- `correction_speed_params` = Speed correction factor

**Physical Interpretation:**
```
time_μs_per_pixel represents conveyor speed:
  • Smaller value → Faster conveyor (less time per pixel)
  • Larger value → Slower conveyor (more time per pixel)

Example values:
  • 500 μs/px  → Very fast (2,000 pixels per second)
  • 1,000 μs/px → Medium (1,000 pixels per second)
  • 2,000 μs/px → Slow (500 pixels per second)
```

### Object Height Calculation

Given IR sensor START and END timestamps, calculate object height:

```
h_obj = ⌊(t_IR_end - t_IR_start) / time_μs_per_pixel⌋
```

**Complete Example:**
```
Scenario: A tile passes through the IR sensor

Given:
  t_IR_start = 10,000,000 μs  (IR sensor detects object entering)
  t_IR_end   = 10,800,000 μs  (IR sensor detects object exiting)
  time_μs_per_pixel = 1,000 μs/px

Calculate object height:
  Object duration = 10,800,000 - 10,000,000 = 800,000 μs
  h_obj = 800,000 / 1,000 = 800 pixels

Result: The object's histogram will be 800 pixels tall
```

---

## Circular Buffer Mathematics

### What is the Circular Buffer?

The histogram is stored in a circular buffer that "scrolls" as the conveyor moves. Think of it as a long roll of paper that wraps around:

```
CIRCULAR BUFFER CONCEPT (max_height = 4096 pixels)

Physical interpretation: A very tall histogram that wraps around

Index 0    ┌─────────────────┐
           │                 │ ← "Top" of buffer
           │                 │
           │   [Events...]   │
Index 500  │                 │ ← Current write position (circular_offset_y)
           │                 │
           │   [Events...]   │
           │                 │
           │                 │
           │                 │
Index 4095 └─────────────────┘ ← "Bottom" wraps to top

As time passes, circular_offset_y moves UPWARD (decreases)
because the conveyor moves objects DOWNWARD
```

### Circular Offset Update Formula

The circular offset tracks where new events are written in the buffer.

**Continuous Form:**
```
y_cumulative(t) = y_cumulative(t₀) - ∫[t₀,t] (correction_speed_params / time_μs_per_pixel) dt

                = y_cumulative(t₀) - (correction_speed_params × (t - t₀)) / time_μs_per_pixel
```

**Discrete Update Formula:**
```
y_cumulative_new = y_cumulative_old - Δy_px

where:
  Δy_px = (correction_speed_params × Δt_μs) / time_μs_per_pixel
  Δt_μs = t_new - t_old
```

**Circular Index (with wraparound):**
```
circular_offset_y = ⌊y_cumulative⌋ mod max_height

If result is negative:
  circular_offset_y = circular_offset_y + max_height
```

**Why Offset Decreases:**
```
Physical world:  Objects move DOWN (away from camera)
Buffer logic:    New events written at DECREASING Y positions
Effect:          Buffer appears to "scroll" with the conveyor
```

### Offset Calculation Function

To find the buffer position for a given timestamp:

```
get_offset_circle_offset_y(t) = (y_cumulative_current - Δy_from_current) mod max_height

where:
  Δy_from_current = (correction_speed_params × (t - t_last)) / time_μs_per_pixel
  y_cumulative_current = current cumulative offset at t_last
  t_last = last processed timestamp
```

**Example Calculation:**
```
Current state:
  y_cumulative_current = 3000.0 px
  t_last = 20,000,000 μs
  max_height = 4096
  time_μs_per_pixel = 1,000 μs/px
  correction_speed_params = 1.0

Query: What is offset at t = 20,500,000 μs?

Calculate:
  Δt = 20,500,000 - 20,000,000 = 500,000 μs
  Δy = (1.0 × 500,000) / 1,000 = 500 px

  y_cumulative_at_t = 3000 - 500 = 2500.0 px
  circular_offset_y = 2500 mod 4096 = 2500

Answer: Offset is at index 2500
```

---

## Histogram Cutting Algorithm

### Time Synchronization: IR to Event Camera

The IR sensor and event camera have independent clocks. We synchronize them using an anchor point.

**Anchor-Based Translation:**
```
t_EVS = t_EVS_anchor + (t_IR - t_IR_anchor)

where:
  t_IR_anchor   = IR sensor timestamp at calibration object
  t_EVS_anchor  = Event camera timestamp at same calibration object
  t_IR          = New IR timestamp to translate
  t_EVS         = Resulting event camera time
```

**Setup Process:**
```
1. Wait for Nth object (calibration phase)
2. Record t_IR_anchor when IR START signal received
3. Record t_EVS_anchor as timestamp of first event for that object
4. All subsequent IR times are translated using this relationship
```

**Example:**
```
Calibration (Object 10):
  t_IR_anchor  = 5,000,000 μs   (IR clock)
  t_EVS_anchor = 50,000,000 μs  (Camera clock)

New object arrives (Object 11):
  t_IR_start = 7,500,000 μs     (IR sensor detects START)

  Translate to camera time:
  t_EVS_start = 50,000,000 + (7,500,000 - 5,000,000)
              = 50,000,000 + 2,500,000
              = 52,500,000 μs

Result: In the event camera's time domain, this object started at 52.5 seconds
```

### Critical Timing Points

For each object, we need 5 key timestamps:

```
1. IR Detection Times:
   t_IR_start : IR sensor START signal
   t_IR_end   : IR sensor END signal

2. Translated EVS Times:
   t_EVS_start = translate_ir_to_evs(t_IR_start)
   t_EVS_end   = translate_ir_to_evs(t_IR_end)

3. Point of View (POV) Times:
   t_enter_POV = t_EVS_end + ir_pov_diff_μs
   t_leave_POV = t_enter_POV + pov_duration_μs

4. Cut Times:
   t_cut_start = t_enter_POV
   t_cut_end   = t_cut_start + obj_duration_μs

   where: obj_duration_μs = t_EVS_end - t_EVS_start

5. Clear Times:
   t_clear_start = t_prev_obj_end + ir_pov_diff_μs
   t_clear_end   = t_cut_end
```

**Parameters:**
- `ir_pov_diff_μs`: Time for object to travel from IR sensor to camera view
- `pov_duration_μs`: How long object stays in camera's field of view
- `obj_duration_μs`: How long object takes to pass IR sensor

### Spatial Coordinates for Cutting

Convert time points to Y-coordinates in the circular buffer:

```
y_start = get_offset_circle_offset_y(t_cut_start)   // Top of object
y_end   = get_offset_circle_offset_y(t_cut_end)     // Bottom of object
y_clear = get_offset_circle_offset_y(t_clear_start) // Gap clearing start
```

### Histogram Extraction: Two Cases

#### Case 1: Normal (No Wraparound)

**Condition:** `start_offset_y >= end_offset_y`

```
BUFFER:                         EXTRACT:

Index                           ┌──────────┐
  0   [         ]                │          │
 ...  [         ]                │  Object  │
 400  [         ] ← end_y        │  Region  │
 ...  [ Object  ]                │  (copy)  │
 700  [         ] ← start_y      │          │
 ...  [         ]                └──────────┘
4095  [         ]                Height = 301 pixels

Operation:
  object_histogram = buffer[end_y : start_y+1, :]
                   = buffer[400:701, :]

  buffer[400:701, :] = 0  // Clear extracted region
```

**Height Calculation:**
```
h_extract = start_offset_y - end_offset_y + 1
          = 700 - 400 + 1
          = 301 pixels
```

#### Case 2: Wraparound

**Condition:** `start_offset_y < end_offset_y` (wrapped around buffer boundary)

```
BUFFER:                         EXTRACT:

Index                           ┌──────────┐
  0   [         ]                │  Part 2  │
 ...  [ Object  ]                │  (Top)   │
 200  [         ] ← start_y      │          │
 ...  [         ]                ├══════════┤
3800  [         ]                │  Part 1  │
 ...  [ Object  ]                │ (Bottom) │
3900  [         ] ← end_y        │          │
 ...  [         ]                └──────────┘
4095  [         ]                Height = 397 pixels

Operation:
  part1 = buffer[end_y:, :]        // Bottom to buffer end
        = buffer[3900:4096, :]     // 196 pixels

  part2 = buffer[:start_y+1, :]    // Buffer start to top
        = buffer[0:201, :]         // 201 pixels

  object_histogram = vstack([part1, part2])  // Stack vertically

  // Clear both parts
  buffer[3900:4096, :] = 0
  buffer[0:201, :] = 0
```

**Height Calculation:**
```
h_extract = (max_height - end_offset_y) + (start_offset_y + 1)
          = (4096 - 3900) + (200 + 1)
          = 196 + 201
          = 397 pixels
```

### Gap Clearing Between Objects

To prevent contamination from conveyor surface or previous objects:

```
Clear Region Formula:

y_clear_start = (y_prev_obj + obj_margin_pixel) mod max_height
y_clear_end   = y_current_obj_end

Condition for clearing:
  if y_clear_start ≠ y_current_obj_start:
      clear_region(y_clear_start, y_clear_end)
```

**Visual Representation:**
```
Buffer Y-axis:

┌──────────────────┐
│ Previous Object  │ ← y_prev_obj (from previous cut)
├──────────────────┤
│ MARGIN (5-10 px) │ ← obj_margin_pixel (safety gap)
├──────────────────┤
│                  │
│  CLEAR REGION    │ ← Set these pixels to 0
│  (Gap on belt)   │
│                  │
├──────────────────┤ ← y_current_obj_end
│                  │
│ Current Object   │ ← Extract this region
│                  │
├──────────────────┤ ← y_current_obj_start
│ Future Events    │
└──────────────────┘
```

---

## Calibration Formulas

### Auto Calibration Mode (SKIP_CALIBRATION=0)

Automatically determines optimal processing parameters from sample objects.

**Process:**
```
1. Collect N objects (CALIBRATION_OBJ_COUNT, typically 10)

2. For each object, calculate:
   activity = sum(|pixel_value - background_value|)

   Only keep if: activity > CALIBRATION_ACTIVITY_THRESHOLD

3. After N valid objects collected:

   a) Activity Threshold:
      avg_activity = mean([obj.activity for obj in calibration_objects])

   b) Trigger Zone Height:
      trigger_zone_px = calculate_optimal_zone(calibration_objects)

   c) Speed Correction:
      speed_correction = calculate_speed_from_objects(calibration_objects)

4. Update system parameters and switch to production mode
```

**Activity Calculation:**
```
For histogram H (height × width):

activity = Σ Σ |H[y, x] - CENTER_HIS_VALUE|
          y=0 x=0

where CENTER_HIS_VALUE is the background pixel value (typically 128)

This measures how "active" or "eventful" the object is
```

**When to Use:**
- First-time setup
- New product types
- Changed conveyor speed
- Different camera position

### Production Mode (SKIP_CALIBRATION=1)

Uses predefined calibration values from files.

**Required Files:**
```
1. INTRINSIC_PATH (intrinsics.json):
   {
     "camera_matrix": [[fx, 0, cx], [0, fy, cy], [0, 0, 1]],
     "dist_coeffs": [k1, k2, p1, p2, k3]
   }

2. PERSPECTIVE_PATH (perspective.json):
   {
     "perspective_matrix": [[h11, h12, h13], [...], [...]],
     "output_size": [width, height]
   }

3. SPEED_PATH (speed.json):
   {
     "time_us_per_pixel": 1000.0,
     "correction_speed_params": 1.0
   }
```

**When to Use:**
- Production environment with stable conditions
- Repeatable product characteristics
- Time-critical operations

---

## GPU Acceleration Kernels

### Histogram Accumulation CUDA Kernel

The most performance-critical operation: adding events to the histogram.

**Kernel Signature:**
```c
extern "C" __global__
void fused_lut_motion_histogram(
    const float* x_in,              // Event X coordinates
    const float* y_in,              // Event Y coordinates
    const float* p_in,              // Event polarities
    const double* t_in,             // Event timestamps
    const float* x_lut_flat,        // X coordinate lookup table
    const float* y_lut_flat,        // Y coordinate lookup table
    float* histogram,               // Output histogram buffer
    int n_events,                   // Number of events
    int lut_width,                  // LUT dimensions
    int lut_height,
    int hist_width,                 // Histogram dimensions
    int hist_max_height,
    int circular_offset_y,          // Current buffer offset
    double current_timestamp,       // Reference time
    double time_us_per_pixel,       // Speed calibration
    float on_value,                 // Pixel increment for ON events
    float off_value                 // Pixel decrement for OFF events
)
```

**Per-Thread Algorithm:**
```c
// Step 1: Get thread ID and event index
int tid = blockDim.x * blockIdx.x + threadIdx.x;
if (tid >= n_events) return;

// Step 2: Read raw event
float x_raw = x_in[tid];
float y_raw = y_in[tid];
float polarity = p_in[tid];
double event_time = t_in[tid];

// Step 3: LUT Lookup (intrinsic + perspective correction)
int x_idx = clamp((int)roundf(x_raw), 0, lut_width - 1);
int y_idx = clamp((int)roundf(y_raw), 0, lut_height - 1);

int lut_idx = y_idx * lut_width + x_idx;
float x_corrected = x_lut_flat[lut_idx];
float y_corrected = y_lut_flat[lut_idx];

// Skip if invalid (marked with -1 in LUT)
if (x_corrected < 0.0f || y_corrected < 0.0f) return;

// Step 4: Motion Compensation
double time_delta = current_timestamp - event_time;
float y_motion_comp = y_corrected - (float)(time_delta / time_us_per_pixel);

// Step 5: Circular Buffer Indexing
int x_final = (int)roundf(x_corrected);
int y_final_raw = (int)roundf(y_motion_comp);

// Bounds check
if (x_final < 0 || x_final >= hist_width) return;

// Apply circular offset with wraparound
int y_final = (circular_offset_y + y_final_raw) % hist_max_height;
if (y_final < 0) y_final += hist_max_height;

// Step 6: Atomic Histogram Update
int hist_idx = y_final * hist_width + x_final;
float value = (polarity > 0.5f) ? on_value : off_value;

atomicAdd(&histogram[hist_idx], value);
```

**Performance Formula:**
```
Processing Rate = (GPU_cores × Clock_MHz × Events_per_thread) / Total_memory_accesses

For RTX 3090:
  GPU_cores ≈ 10,496 CUDA cores
  Clock ≈ 1,700 MHz
  Typical: 50-100 million events/second
```

### Lookup Table (LUT) Generation

Pre-computes intrinsic + perspective transformations for speed.

**LUT Creation Process:**
```python
# For each pixel in the sensor
for y in range(sensor_height):
    for x in range(sensor_width):
        # Step 1: Undistort (intrinsic calibration)
        x_undist, y_undist = cv2.undistortPoints(
            (x, y),
            camera_matrix,
            dist_coeffs
        )

        # Step 2: Apply perspective warp
        x_warp, y_warp = apply_perspective_matrix(
            x_undist,
            y_undist,
            perspective_matrix
        )

        # Step 3: Store in LUT
        if valid_coordinates(x_warp, y_warp):
            x_lut[y, x] = x_warp
            y_lut[y, x] = y_warp
        else:
            x_lut[y, x] = -1  # Invalid marker
            y_lut[y, x] = -1
```

**LUT Benefits:**
```
Without LUT:
  Per event: 20+ floating point operations

With LUT:
  Per event: 2 memory lookups + simple arithmetic

Speed improvement: 10-50× faster
```

---

## Complete Parameter Reference

### Speed and Timing Parameters

| Parameter | Formula Usage | Typical Range | Units | Description |
|-----------|---------------|---------------|-------|-------------|
| `time_μs_per_pixel` | `Δy = Δt / time_μs_per_pixel` | 800-1200 | μs/px | Time for conveyor to move 1 pixel |
| `correction_speed_params` | `Δy = params × Δt / time_μs_per_pixel` | 0.95-1.05 | - | Speed fine-tuning multiplier |
| `ir_pov_diff_μs` | `t_pov = t_IR_end + ir_pov_diff` | 30,000-100,000 | μs | Travel time from IR to camera |
| `pov_duration_μs` | `t_leave = t_enter + pov_duration` | 50,000-200,000 | μs | Time object visible to camera |
| `MIN_IR_OBJ_DURATION_MS` | Validation threshold | 100-500 | ms | Minimum valid object duration |
| `MAX_IR_OBJ_DURATION_MS` | Validation threshold | 2000-10000 | ms | Maximum valid object duration |

### Histogram Parameters

| Parameter | Formula Usage | Typical Value | Units | Description |
|-----------|---------------|---------------|-------|-------------|
| `ON_EVENT_HIS_VALUE` | `H[y,x] += ON_VALUE` | 3-10 | intensity | Pixel increment for ON events |
| `OFF_EVENT_HIS_VALUE` | `H[y,x] -= OFF_VALUE` | 3-10 | intensity | Pixel decrement for OFF events |
| `CENTER_HIS_VALUE` | `H[:,:] = CENTER_VALUE` initially | 128 | intensity | Background pixel value |
| `HISTOGRAM_ZERO` | Normalization: `H[H==CENTER]=0` | 0 or 1 | flag | Whether to zero-center histogram |
| `HIS_MAX_HEIGHT` | Maximum object height clipping | 1200-2400 | pixels | Max histogram height before clipping |

### Buffer Parameters

| Parameter | Formula Usage | Typical Value | Units | Description |
|-----------|---------------|---------------|-------|-------------|
| `max_height` | `circular_offset = y % max_height` | 4096 | pixels | Circular buffer height |
| `width` | Histogram width dimension | 1280 | pixels | Histogram width (from perspective) |
| `obj_margin_pixel` | `y_clear = y_prev + margin` | 5-10 | pixels | Gap clearing safety margin |

### Segmentation Thresholds

| Parameter | Formula Usage | Typical Value | Range | Description |
|-----------|---------------|---------------|-------|-------------|
| `MASK_IMG_THRESH_1` | `mask = H > thresh1` | 100 | 50-150 | Low threshold for double thresholding |
| `MASK_IMG_THRESH_2` | `mask = H > thresh2` | 200 | 150-250 | High threshold for segmentation |
| `MASK_MINIMAL_AREA` | `if area(contour) > min_area` | 500 | 100-2000 | Minimum object area in pixels |
| `HIS_BLUR_KERNEL_SIZE` | Gaussian blur size | 5 | 3, 5, 7 | Blur kernel (must be odd) |

### Calibration Parameters

| Parameter | Formula Usage | Typical Value | Range | Description |
|-----------|---------------|---------------|-------|-------------|
| `SKIP_CALIBRATION` | Mode selection flag | 0 or 1 | {0, 1} | 0=auto calibrate, 1=use files |
| `CALIBRATION_OBJ_COUNT` | Collection loop count | 10 | 5-20 | Objects needed for calibration |
| `CALIBRATION_ACTIVITY_THRESHOLD` | `if activity > thresh` | 1000 | 500-5000 | Minimum activity for valid object |

---

## Practical Examples

### Example 1: Processing a Single Object

**Scenario:** A ceramic tile passes through the system.

**Input Data:**
```
IR Sensor Signals:
  t_IR_start = 10,000,000 μs
  t_IR_end   = 10,500,000 μs

System Parameters:
  time_μs_per_pixel = 1,000 μs/px
  correction_speed_params = 1.0
  ir_pov_diff_μs = 50,000 μs
  pov_duration_μs = 100,000 μs
  max_height = 4096 px
  width = 1280 px

Anchor Points (from calibration):
  t_IR_anchor = 8,000,000 μs
  t_EVS_anchor = 40,000,000 μs

Current Buffer State:
  circular_offset_y = 2500
  y_cumulative = 2500.0 px
  t_last = 11,000,000 μs
```

**Step-by-Step Processing:**

**Step 1: Translate IR times to EVS domain**
```
t_EVS_start = t_EVS_anchor + (t_IR_start - t_IR_anchor)
            = 40,000,000 + (10,000,000 - 8,000,000)
            = 40,000,000 + 2,000,000
            = 42,000,000 μs

t_EVS_end = t_EVS_anchor + (t_IR_end - t_IR_anchor)
          = 40,000,000 + (10,500,000 - 8,000,000)
          = 40,000,000 + 2,500,000
          = 42,500,000 μs
```

**Step 2: Calculate object dimensions**
```
obj_duration_μs = t_EVS_end - t_EVS_start
                = 42,500,000 - 42,000,000
                = 500,000 μs

obj_height_px = obj_duration_μs / time_μs_per_pixel
              = 500,000 / 1,000
              = 500 pixels
```

**Step 3: Calculate cutting timestamps**
```
t_enter_POV = t_EVS_end + ir_pov_diff_μs
            = 42,500,000 + 50,000
            = 42,550,000 μs

t_cut_start = t_enter_POV
            = 42,550,000 μs

t_cut_end = t_cut_start + obj_duration_μs
          = 42,550,000 + 500,000
          = 43,050,000 μs
```

**Step 4: Calculate Y coordinates in buffer**
```
For t_cut_start = 42,550,000 μs:
  Δt = 42,550,000 - 11,000,000 = 31,550,000 μs
  Δy = (1.0 × 31,550,000) / 1,000 = 31,550 px
  y_cumulative = 2500.0 - 31,550 = -29,050.0 px
  y_start = -29,050 mod 4096 = 3134 px

For t_cut_end = 43,050,000 μs:
  Δt = 43,050,000 - 11,000,000 = 32,050,000 μs
  Δy = (1.0 × 32,050,000) / 1,000 = 32,050 px
  y_cumulative = 2500.0 - 32,050 = -29,550.0 px
  y_end = -29,550 mod 4096 = 2634 px
```

**Step 5: Extract histogram (wraparound case)**
```
Since y_start (3134) > y_end (2634), this is a wraparound case.

Part 1 (bottom):
  buffer[2634:4096, :] → 1462 rows

Part 2 (top):
  buffer[0:3135, :] → 3135 rows

Total extracted height:
  h_extract = 1462 + 3135 = 4597 pixels...

Wait! This is wrong. Let me recalculate properly.

Actually, since start_offset_y (3134) > end_offset_y (2634),
this is NOT a wraparound case. It's normal extraction.

object_histogram = buffer[2634:3135, :]
Height = 3135 - 2634 = 501 rows

(Close to our calculated 500 pixels - the small difference is
due to rounding and the inclusive range)
```

**Step 6: Clear the region**
```
buffer[2634:3135, :] = 0
```

**Step 7: Output**
```
Result:
  object_histogram.shape = (501, 1280)
  obj_id = (assigned by system)
  Ready for segmentation and AI processing
```

### Example 2: Calibration Calculation

**Scenario:** Auto-calibration with 10 objects.

**Collected Data:**
```
Object 1: activity = 45,000, height = 480 px, duration = 480,000 μs
Object 2: activity = 48,000, height = 490 px, duration = 490,000 μs
Object 3: activity = 46,500, height = 485 px, duration = 485,000 μs
Object 4: activity = 47,200, height = 488 px, duration = 488,000 μs
Object 5: activity = 46,800, height = 486 px, duration = 486,000 μs
Object 6: activity = 48,500, height = 492 px, duration = 492,000 μs
Object 7: activity = 47,000, height = 487 px, duration = 487,000 μs
Object 8: activity = 46,000, height = 484 px, duration = 484,000 μs
Object 9: activity = 48,200, height = 491 px, duration = 491,000 μs
Object 10: activity = 47,500, height = 489 px, duration = 489,000 μs
```

**Calculations:**

**1. Average Activity Threshold:**
```
avg_activity = (45000 + 48000 + 46500 + 47200 + 46800 +
                48500 + 47000 + 46000 + 48200 + 47500) / 10
             = 470,700 / 10
             = 47,070

Use this as CALIBRATION_ACTIVITY_THRESHOLD for future objects
```

**2. Speed Calibration:**
```
Assuming initial time_μs_per_pixel = 1,000 μs/px

For each object, calculate actual time per pixel:
  time_per_px[i] = duration[i] / height[i]

Object 1: 480,000 / 480 = 1,000.0 μs/px
Object 2: 490,000 / 490 = 1,000.0 μs/px
Object 3: 485,000 / 485 = 1,000.0 μs/px
... (all should be approximately 1,000 if calibration is correct)

avg_time_per_pixel = 1,000.0 μs/px (confirmed)

This validates that time_μs_per_pixel = 1,000 is correct.
If average were different, update the parameter.
```

**3. Determine Trigger Zone:**
```
Based on object heights, the active region is consistently around 485-490 px.

Set CALIBRATION_TRIGGER_ZONE_HEIGHT_PX = 100 px
(This is the zone where IR sensor detection is most reliable)
```

### Example 3: Event Processing Through Pipeline

**Scenario:** A single event from camera to histogram.

**Input Event:**
```
Raw Event:
  x = 640 px
  y = 360 px
  t = 42,000,000 μs
  p = 1 (ON event)
```

**System State:**
```
Current timestamp: t_current = 42,100,000 μs
circular_offset_y = 2000
time_μs_per_pixel = 1,000 μs/px
ON_EVENT_HIS_VALUE = 5
```

**Processing Steps:**

**Step 1: Intrinsic Correction (via LUT)**
```
LUT_x[360, 640] = 638.5
LUT_y[360, 640] = 358.2

x_undist = 638.5
y_undist = 358.2
```

**Step 2: Perspective Warp (via LUT, already applied)**
```
x_warp = 638.5
y_warp = 358.2
```

**Step 3: Motion Compensation**
```
time_delta = t_current - t_event
           = 42,100,000 - 42,000,000
           = 100,000 μs

y_offset = time_delta / time_μs_per_pixel
         = 100,000 / 1,000
         = 100 px

y_compensated = y_warp - y_offset
              = 358.2 - 100
              = 258.2 px
```

**Step 4: Circular Buffer Indexing**
```
x_final = round(638.5) = 639
y_final_raw = round(258.2) = 258

y_final = (circular_offset_y + y_final_raw) % max_height
        = (2000 + 258) % 4096
        = 2258
```

**Step 5: Histogram Update**
```
Since this is an ON event (p = 1):
  value = ON_EVENT_HIS_VALUE = 5

histogram[2258, 639] += 5
```

**Result:**
```
The histogram pixel at row 2258, column 639 is incremented by 5.

If this pixel receives more events, its value accumulates:
  Initial: 128 (CENTER_HIS_VALUE)
  After 1 ON event: 128 + 5 = 133
  After 2 ON events: 133 + 5 = 138
  After 3 ON events: 138 + 5 = 143
  ...
```

---

## Summary of Key Formulas

**Most Important Equations:**

1. **Speed Equation (converts time to space):**
   ```
   Δy_px = (correction_speed_params × Δt_μs) / time_μs_per_pixel
   ```

2. **Circular Offset Update:**
   ```
   y_cumulative_new = y_cumulative_old - Δy_px
   circular_offset_y = y_cumulative mod max_height
   ```

3. **IR to EVS Time Translation:**
   ```
   t_EVS = t_EVS_anchor + (t_IR - t_IR_anchor)
   ```

4. **Cutting Timestamps:**
   ```
   t_cut_start = t_EVS_end + ir_pov_diff_μs
   t_cut_end = t_cut_start + (t_EVS_end - t_EVS_start)
   ```

5. **Spatial Coordinates:**
   ```
   y_offset(t) = (y_cumulative - (t - t_last) / time_μs_per_pixel) mod max_height
   ```

6. **Object Height:**
   ```
   h_obj = (t_IR_end - t_IR_start) / time_μs_per_pixel
   ```

**Remember:** All spatial calculations ultimately derive from the fundamental relationship between time and space defined by `time_μs_per_pixel`.

---

**Document Version:** 1.0
**Last Updated:** 2025-10-15
**Author:** EVS Logic Development Team

This comprehensive guide synthesizes mathematical formulas from:
- DATAFLOW_IR_HISTOGRAM.md
- OBJECT_HISTOGRAM_CUTTING.md
- README.md
