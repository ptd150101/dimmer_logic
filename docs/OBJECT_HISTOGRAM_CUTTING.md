# Object Histogram Cutting: Mathematical Formulation and Implementation

**File**: Technical documentation for histogram object extraction and circular buffer management

**Purpose**: Detailed specification of cutting object histograms from continuous event stream with mathematical formulations, timing calculations, offset management, and buffer clearing operations.

---

## Table of Contents
- [Overview](#overview)
- [Mathematical Foundations](#mathematical-foundations)
- [Timing System](#timing-system)
- [Offset Calculation](#offset-calculation)
- [Cutting Algorithm](#cutting-algorithm)
- [Clearing Operations](#clearing-operations)
- [Edge Cases and Wraparound](#edge-cases-and-wraparound)
- [Implementation Details](#implementation-details)
- [Performance Considerations](#performance-considerations)

---

## Overview

### Problem Statement

The system processes event-based camera data for moving objects on a conveyor belt. Events are accumulated in a **circular buffer** (histogram) that continuously scrolls as the conveyor moves. When an object passes through the field of view, we need to:

1. **Cut** the histogram region containing the object
2. **Clear** the gap between objects
3. **Export** the cut histogram for further processing
4. **Maintain** buffer continuity for subsequent objects

### System Overview Diagram

```
┌─────────────────────────────────────────────────────────────────────────┐
│                          CONVEYOR BELT SYSTEM                            │
└─────────────────────────────────────────────────────────────────────────┘

   Conveyor Motion Direction: ──────────────────────────►

   ┌───────┐        ┌───────┐        ┌───────┐
   │ Obj 1 │        │ Obj 2 │        │ Obj 3 │
   └───────┘        └───────┘        └───────┘
      ↓                ↓                ↓
      │                │                │
   ┌──┴────────────────┴────────────────┴──┐
   │      IR SENSOR (Beam Break)           │  ← Detects START/END
   └───────────────────────────────────────┘
      │                                  │
      │ ir_pov_diff_μs (travel time)    │
      ↓                                  ↓
   ┌──────────────────────────────────────┐
   │   EVENT CAMERA (Point of View)       │  ← Captures events
   └──────────────────────────────────────┘
      │
      ↓
   ┌──────────────────────────────────────┐
   │   CIRCULAR HISTOGRAM BUFFER (GPU)    │
   │                                      │
   │   ┌──────────────────────────────┐  │
   │   │  max_height = 4096 px        │  │
   │   │  width = 1280 px             │  │
   │   │                              │  │
   │   │  [Obj 3 Bottom]              │  │  ← Newest
   │   │  [Obj 2 Complete] ← Extract! │  │
   │   │  [Obj 1 Top    ]             │  │
   │   │  [          ... ]            │  │  ← Oldest
   │   └──────────────────────────────┘  │
   │          ↓           ↓               │
   └──────────┼───────────┼───────────────┘
              │           │
         CUT & CLEAR   EXPORT
              ↓           ↓
         ┌─────────┐  ┌──────────┐
         │ Clear   │  │ Object   │
         │ Gap     │  │ Histogram│
         └─────────┘  └──────────┘
```

### Key Challenges

- Objects move continuously; histogram must scroll with conveyor motion
- Circular buffer wraparound at boundaries
- Time synchronization between IR sensor (object detection) and event camera
- Precise calculation of spatial positions from temporal signals

---

## Mathematical Foundations

### 1. Coordinate Systems

#### Event Coordinate System
```
Event (x, y, t, p) where:
  x ∈ [0, width)     : Horizontal pixel coordinate
  y ∈ [0, height)    : Vertical pixel coordinate
  t ∈ ℤ⁺             : Timestamp in microseconds (μs)
  p ∈ {0, 1}         : Polarity (0=OFF, 1=ON)
```

#### Histogram Circular Buffer
```
H(y, x) where:
  y ∈ [0, max_height) : Circular buffer row index
  x ∈ [0, width)      : Column index
  max_height >> height: Buffer is oversized for circular operation
```

#### Transformation Pipeline
```
Event → Intrinsic Correction → Perspective Warp → Motion Compensation → Histogram
(x,y)      (x_undist, y_undist)    (x_warp, y_warp)    (x_final, y_final)      H[y,x]
```

---

### 2. Time-to-Space Mapping

The core of the cutting algorithm is converting temporal measurements (IR sensor timing) to spatial positions (Y coordinates in the histogram).

#### Conveyor Speed Model

```
Δy_px = (correction_speed_params × Δt_μs) / time_μs_per_pixel
```

Where:
- `Δy_px` = Distance traveled in pixels
- `Δt_μs` = Time elapsed in microseconds
- `time_μs_per_pixel` = Calibrated constant mapping time to vertical distance
- `correction_speed_params` = Speed correction factor (typically ≈ 1.0)

**Physical Interpretation:**
- `time_μs_per_pixel` represents how many microseconds it takes for the conveyor to move one pixel
- Smaller values → faster conveyor
- Example: If `time_μs_per_pixel = 100`, conveyor moves 1 pixel every 100μs

#### Visual Representation of Time-to-Space Conversion

```
TIME DOMAIN                           SPACE DOMAIN (Histogram)
(microseconds)                        (pixels)

t₀ = 0 μs ────────────────────────►  y = 0 px
    │                                     │
    │  Δt = 100 μs                        │  Δy = 1 px
    │  (time_μs_per_pixel = 100)          │
    ↓                                     ↓
t₁ = 100 μs ──────────────────────►  y = 1 px
    │                                     │
    │  Δt = 100 μs                        │  Δy = 1 px
    │                                     │
    ↓                                     ↓
t₂ = 200 μs ──────────────────────►  y = 2 px
    │                                     │
    ⋮                                     ⋮

OBJECT EXAMPLE:
                                      ┌─────────────┐
t_start = 1,000,000 μs ──────────►    │             │
    │                                 │   OBJECT    │
    │ Object Duration                 │   HEIGHT    │
    │ = 500,000 μs                    │   = 500 px  │
    │                                 │             │
    ↓                                 │             │
t_end = 1,500,000 μs ────────────►    └─────────────┘

Formula: h_obj = (t_end - t_start) / time_μs_per_pixel
               = 500,000 μs / 1,000 μs/px
               = 500 pixels
```

#### Object Height Calculation

Given IR sensor START and END timestamps, object height in pixels:

```
h_obj = ⌊(t_IR_end - t_IR_start) / time_μs_per_pixel⌋
```

**Example:**
```
t_IR_start = 1,000,000 μs
t_IR_end   = 1,500,000 μs
time_μs_per_pixel = 1,000 μs/px

h_obj = (1,500,000 - 1,000,000) / 1,000 = 500 pixels
```

---

### 3. Circular Buffer Offset

The circular buffer continuously rotates as events are added. The offset tracks the "current" writing position.

#### Circular Buffer Visualization

```
CIRCULAR BUFFER CONCEPT (max_height = 10 for illustration)

Time t₀:                    Time t₁ (later):              Time t₂ (wraparound):
circular_offset_y = 7       circular_offset_y = 5         circular_offset_y = 1

   Index                       Index                         Index
   ┌───┬────────┐             ┌───┬────────┐               ┌───┬────────┐
 0 │   │ Old    │           0 │   │ Old    │             0 │   │        │
   ├───┼────────┤             ├───┼────────┤               ├───┼────────┤
 1 │   │ Data   │           1 │   │ Data   │             1 │ ◄─┼─ Write │ ← Current write pos
   ├───┼────────┤             ├───┼────────┤               ├───┼────────┤
 2 │   │        │           2 │   │        │             2 │   │  Pos   │
   ├───┼────────┤             ├───┼────────┤               ├───┼────────┤
 3 │   │        │           3 │   │        │             3 │   │        │
   ├───┼────────┤             ├───┼────────┤               ├───┼────────┤
 4 │   │        │           4 │   │        │             4 │   │ Old    │
   ├───┼────────┤             ├───┼────────┤               ├───┼────────┤
 5 │   │        │           5 │ ◄─┼─ Write │ ← Current   5 │   │ Data   │
   ├───┼────────┤             ├───┼────────┤               ├───┼────────┤
 6 │   │        │           6 │   │  Pos   │             6 │   │ (will  │
   ├───┼────────┤             ├───┼────────┤               ├───┼────────┤
 7 │ ◄─┼─ Write │ ← Current 7 │   │        │             7 │   │  wrap) │
   ├───┼────────┤             ├───┼────────┤               ├───┼────────┤
 8 │   │  Pos   │           8 │   │ Recent │             8 │   │ Recent │
   ├───┼────────┤             ├───┼────────┤               ├───┼────────┤
 9 │   │ Recent │           9 │   │ Events │             9 │   │ Events │
   └───┴────────┘             └───┴────────┘               └───┴────────┘

   Offset moves UP (decreases) as time progresses and conveyor moves DOWN
   When offset < 0, it wraps around: offset = offset % max_height
```

#### Cumulative Offset Evolution

```
y_cumulative(t) = y_cumulative(t₀) - ∫[t₀,t] (correction_speed_params / time_μs_per_pixel) dt
                = y_cumulative(t₀) - (correction_speed_params × (t - t₀)) / time_μs_per_pixel
```

#### Discrete Update Formula

```
y_cumulative(t_new) = y_cumulative(t_old) - Δy_px
Δy_px = (correction_speed_params × (t_new - t_old)) / time_μs_per_pixel
```

#### Circular Index

```
circular_offset_y = ⌊y_cumulative⌋ mod max_height
```

**Why Offset Decreases:**
- Conveyor moves objects **downward** (in physical space)
- New events are written at **decreasing Y positions** in the buffer
- This creates the effect of the histogram "scrolling" with the conveyor

**Implementation (from `accumulator.py:244-259`):**
```python
def update_cumulative_y_offset(self, current_time_us: int):
    if self.last_timestamp_us == 0:
        self.last_timestamp_us = current_time_us

    time_delta_us = current_time_us - self.last_timestamp_us
    if time_delta_us <= 0:
        return

    y_offset_increment_px = (
        self.config.correction_speed_params * time_delta_us / self.time_us_per_pixel
    )
    self.cumulative_y_offset_px -= y_offset_increment_px

    # Update the circular buffer offset
    self.circular_offset_y = int(self.cumulative_y_offset_px) % self.max_height
    self.last_timestamp_us = current_time_us
```

---

## Timing System

### Time Domain Synchronization

Two independent clocks must be synchronized:
1. **IR Sensor Clock** - Detects object START/END via IR beam break
2. **Event Camera Clock** - Timestamps of event data

#### Anchor-Based Translation

**Calibration Phase:**
1. Wait for Nth object (calibration object)
2. Record `t_IR_anchor` when IR START signal received
3. Record `t_EVS_anchor` as timestamp of first event for that object
4. All subsequent IR times are translated to EVS time domain

**Translation Formula:**
```
t_EVS = t_EVS_anchor + (t_IR - t_IR_anchor)
```

Where:
- `t_IR` = IR sensor timestamp (to be translated)
- `t_EVS` = Equivalent event camera timestamp
- `t_IR_anchor`, `t_EVS_anchor` = Calibration anchor points

**Implementation (from `histogram_processor.py:226-238`):**
```python
def _translate_ir_to_evs_time(self, ir_time_us: int) -> int:
    if self.t_ir_anchor is None or self.t_evs_anchor is None:
        logger.warning("Cannot translate time: anchors not set yet")
        return ir_time_us

    delta_from_anchor_ir = ir_time_us - self.t_ir_anchor
    translated_evs_time = self.t_evs_anchor + delta_from_anchor_ir

    return translated_evs_time
```

**Visual Representation of Anchor Translation:**
```
═══════════════════════════════════════════════════════════════════════════
                    ANCHOR-BASED TIME TRANSLATION
═══════════════════════════════════════════════════════════════════════════

IR SENSOR TIMELINE (Independent Clock):
═══════════════════════════════════════════════════════════════════════►
                    t_IR (microseconds)

   0 μs         10,000,000 μs      12,500,000 μs     15,000,000 μs
   │                 │                  │                 │
   │                 │ (Calibration     │                 │
   │                 │  Object N)       │ (Object N+1)    │
   │                 │                  │                 │
   │                 ▼                  ▼                 │
   │            t_IR_anchor        t_IR_start            │
   │                 │                  │                 │
   │                 │                  │                 │
   └─────────────────┼──────────────────┼─────────────────┘
                     │                  │
            Establish│anchor            │ Translate
                     │                  │
                     │    delta_IR = t_IR_start - t_IR_anchor
                     │                = 12,500,000 - 10,000,000
                     │                = 2,500,000 μs
                     │                  │
                     ▼                  ▼
   ┌─────────────────┼──────────────────┼─────────────────┐
   │                 │                  │                 │
   │                 │                  │                 │
   │                 │                  │                 │
   │                 ▼                  ▼                 │
   │           t_EVS_anchor        t_EVS_start           │
   │                 │                  │                 │
   │  (First event   │                  │ = t_EVS_anchor + delta_IR
   │   from Obj N)   │                  │ = 50,000,000 + 2,500,000
   │                 │                  │ = 52,500,000 μs
   │                 │                  │                 │
   0 μs         50,000,000 μs      52,500,000 μs     55,000,000 μs
   │                 │                  │                 │
   ═══════════════════════════════════════════════════════════════════════►
                    t_EVS (microseconds)

EVENT CAMERA TIMELINE (Independent Clock):


SYNCHRONIZATION RELATIONSHIP:
┌────────────────────────────────────────────────────────────────┐
│  For any IR timestamp after anchor:                            │
│                                                                 │
│  t_EVS = t_EVS_anchor + (t_IR - t_IR_anchor)                  │
│                                                                 │
│  The anchor establishes a fixed offset between the two clocks: │
│  offset = t_EVS_anchor - t_IR_anchor                          │
│         = 50,000,000 - 10,000,000                             │
│         = 40,000,000 μs                                        │
│                                                                 │
│  So: t_EVS ≈ t_IR + 40,000,000 μs  (in this example)          │
└────────────────────────────────────────────────────────────────┘

WHY THIS IS NEEDED:
┌────────────────────────────────────────────────────────────────┐
│ The IR sensor and event camera have independent clocks that:   │
│  • Start at different times (different power-on moments)       │
│  • May have slightly different tick rates (clock drift)        │
│  • Have different epoch/zero points                            │
│                                                                 │
│ The anchor point synchronizes them by establishing a known     │
│ correspondence between the two timelines.                      │
└────────────────────────────────────────────────────────────────┘
```

**Numerical Example:**
```
Calibration (Object N, the anchor object):
  t_IR_anchor  = 10,000,000 μs  (IR sensor START signal)
  t_EVS_anchor = 50,000,000 μs  (First event timestamp from camera)

Object N+1 arrives:
  t_IR_start = 12,500,000 μs    (IR sensor START signal)

Translation:
  delta = 12,500,000 - 10,000,000 = 2,500,000 μs
  t_EVS_start = 50,000,000 + 2,500,000 = 52,500,000 μs

Object N+1 ends:
  t_IR_end = 13,000,000 μs      (IR sensor END signal)

Translation:
  delta = 13,000,000 - 10,000,000 = 3,000,000 μs
  t_EVS_end = 50,000,000 + 3,000,000 = 53,000,000 μs
```

---

### Critical Timing Points

For each object, 5 key timestamps define the cutting operation:

#### 1. Object Detection Times (IR Sensor)
```
t_IR_start : IR sensor START signal (object enters IR beam)
t_IR_end   : IR sensor END signal (object exits IR beam)
```

#### 2. Translated EVS Times
```
t_EVS_start = translate_ir_to_evs(t_IR_start)
t_EVS_end   = translate_ir_to_evs(t_IR_end)
```

#### 3. Point of View (POV) Times

The object takes time to travel from IR sensor to camera's point of view.

```
t_enter_POV = t_EVS_end + ir_pov_diff_μs
t_leave_POV = t_enter_POV + pov_duration_μs
```

Where:
- `ir_pov_diff_μs` = Time offset from IR sensor to camera POV
- `pov_duration_μs` = Duration object spends in camera's field of view

#### 4. Cut Times

The histogram region to extract is determined by these timestamps:

```
t_cut_start = t_enter_POV
t_cut_end   = t_cut_start + obj_duration_μs

where: obj_duration_μs = t_EVS_end - t_EVS_start
```

#### 5. Clear Times

The region before the object (gap from previous object) needs clearing:

```
t_clear_start = t_prev_obj_end + ir_pov_diff_μs
t_clear_end   = t_cut_end
```

**Complete Timeline Diagram:**
```
═══════════════════════════════════════════════════════════════════════════
                     OBJECT CUTTING TIMELINE
═══════════════════════════════════════════════════════════════════════════

TIME AXIS: ═════════════════════════════════════════════════════►
           (microseconds)

PHYSICAL       ┌─────────┐
OBJECT:        │ Object  │ ──────────────────►  (moving on conveyor)
               └─────────┘

IR SENSOR:     ┌─────────────────┐
               │  IR START  │ IR END  │
               └─────────────────┘
                    ▲           ▲
                    │           │
               t_IR_start   t_IR_end

                    │  TIME TRANSLATION (anchor-based)
                    │  t_EVS = t_EVS_anchor + (t_IR - t_IR_anchor)
                    ▼

EVS DOMAIN:         ▲           ▲
                    │           │
               t_EVS_start  t_EVS_end ◄── Object detected by IR
                    │           │
                    │           │ + ir_pov_diff_μs (travel time to camera)
                    │           ▼
                    │      t_enter_POV (t_cut_start) ◄─┐
                    │           │                      │
                    │           │                      │  CAMERA
                    │           │ + obj_duration_μs    │  FIELD OF
                    │           ▼                      │  VIEW
                    │      t_cut_end              ◄────┤  (POV)
                    │           │                      │
                    │           │ + remaining_time     │
                    │           ▼                      │
                    │      t_leave_POV            ◄────┘
                    │
                    │  SPATIAL MAPPING
                    │  y = get_offset_circle_offset_y(t)
                    ▼

HISTOGRAM      ═══════════════════════════════════════
BUFFER:        ║                                     ║
(Y-coord)      ║  y_start ◄─────────────────┐       ║
               ║    │                        │       ║
               ║    │    OBJECT REGION       │       ║
               ║    │    (EXTRACT THIS)      │  Cut  ║
               ║    │                        │       ║
               ║    ▼                        │       ║
               ║  y_end ◄───────────────────┘       ║
               ║                                     ║
               ═══════════════════════════════════════

OPERATIONS:    [Translation] ──► [Wait for POV] ──► [Calculate] ──► [Cut & Clear]

KEY FORMULAS:
  • obj_duration_μs = t_EVS_end - t_EVS_start
  • t_cut_start = t_EVS_end + ir_pov_diff_μs
  • t_cut_end = t_cut_start + obj_duration_μs
  • y_start = get_offset_y(t_cut_start)
  • y_end = get_offset_y(t_cut_end)
```

**Implementation (from `histogram_processor.py:472-481`):**
```python
translated_evs_start_time = obj_data.ev_obj_ir_t1
translated_evs_end_time = obj_data.ev_obj_ir_t2

obj_enter_pov_us = translated_evs_end_time + self.ir_pov_diff_us
obj_leave_pov_us = translated_evs_end_time + self.ir_pov_diff_us + self.pov_duration_us
obj_duration_us = translated_evs_end_time - translated_evs_start_time

obj_cut_start_us = obj_enter_pov_us
obj_cut_end_us = obj_cut_start_us + obj_duration_us
obj_clear_start_us = obj_data.pre_obj_event_us + self.ir_pov_diff_us
```

---

## Offset Calculation

### Forward Projection: Time to Y-Coordinate

Given a timestamp `t_μs`, calculate the corresponding Y-coordinate in the circular buffer.

#### Formula

```
y_offset(t) = get_offset_circle_offset_y(t)
            = (y_cumulative_current - Δy_from_current) mod max_height

where:
  Δy_from_current = (correction_speed_params × (t - t_last)) / time_μs_per_pixel
  y_cumulative_current = current cumulative offset
  t_last = last processed timestamp
```

**Implementation (from `accumulator.py:383-391`):**
```python
def get_offset_circle_offset_y(self, time_us: float):
    time_delta_us = time_us - self.last_timestamp_us

    y_offset_increment_px = (
        self.config.correction_speed_params * time_delta_us / self.time_us_per_pixel
    )
    # This is a projection, it does not modify state
    prospective_cumulative_y = self.cumulative_y_offset_px - y_offset_increment_px
    return prospective_cumulative_y % self.max_height
```

### Object Slice Coordinates

For cutting an object:

```
y_start = get_offset_circle_offset_y(t_cut_start)
y_end   = get_offset_circle_offset_y(t_cut_end)
y_clear = get_offset_circle_offset_y(t_clear_start)
```

**Usage (from `histogram_processor.py:556-570`):**
```python
# Update accumulator to latest time before calculating coordinates
self.accumulator.update_cumulative_y_offset(self.accumulator.last_timestamp_us)

pre_obj_ev_y = self.accumulator.get_offset_circle_offset_y(obj_clear_start_us)
start_offset_y = self.accumulator.get_offset_circle_offset_y(obj_cut_start_us)
end_offset_y = self.accumulator.get_offset_circle_offset_y(obj_cut_end_us)
```

**Coordinate Interpretation:**
- `start_offset_y` = Top of object (newest events, higher in buffer)
- `end_offset_y` = Bottom of object (oldest events, lower in buffer)
- `pre_obj_ev_y` = Top of previous object (for gap clearing)

---

## Cutting Algorithm

### Histogram Extraction

The `get_histogram_object` method extracts and clears a histogram region.

#### Case 1: Normal (No Wraparound)
```
Condition: start_offset_y >= end_offset_y

CIRCULAR BUFFER (max_height = 10)          EXTRACTION RESULT

Index  Content                              ┌──────────────────┐
  ┌───┬──────────────┐                      │                  │
0 │   │ Future       │                      │  row 0: end_y    │
  ├───┼──────────────┤                      │         ▼        │
1 │   │ Events       │                      │    ┌─────────┐   │
  ├───┼──────────────┤                      │    │░░░░░░░░░│   │ ← Bottom (oldest)
2 │   │ (not yet)    │                      │    │░Object░│   │
  ├───┼──────────────┤                      │    │░░Region░│   │
3 │   │              │              Extract │    │░░░░░░░░░│   │
  ├───┼──────────────┤              ══════► │    │░░░░░░░░░│   │
4 │ ◄─┼─ end_y       │ ─┐                   │    │░░░░░░░░░│   │
  ├───┼──────────────┤  │                   │    └─────────┘   │
5 │   │   OBJECT     │  │ Extract           │         ▲        │
  ├───┼──────────────┤  │ Region            │  row N: start_y  │
6 │   │   REGION     │  │ (contiguous)      │                  │
  ├───┼──────────────┤  │                   └──────────────────┘
7 │ ◄─┼─ start_y     │ ─┘
  ├───┼──────────────┤        Height = start_y - end_y + 1
8 │   │ Past Events  │               = 7 - 4 + 1 = 4 rows
  ├───┼──────────────┤
9 │   │ (cleared)    │
  └───┴──────────────┘

OPERATION:
  object_histogram = buffer[end_offset_y : start_offset_y+1, :]
                   = buffer[4:8, :]  # Single slice

  buffer[4:8, :] = 0  # Clear the extracted region
```

#### Case 2: Wraparound
```
Condition: start_offset_y < end_offset_y (buffer wrapped around)

CIRCULAR BUFFER (max_height = 10)          EXTRACTION RESULT

Index  Content                              ┌──────────────────┐
  ┌───┬──────────────┐                      │                  │
0 │   │              │                      │  PART 2 (top)    │
  ├───┼──────────────┤                      │   ┌─────────┐    │
1 │   │   OBJECT     │ ─┐                   │   │░░░░░░░░░│    │
  ├───┼──────────────┤  │                   │   │░Object░│    │
2 │ ◄─┼─ start_y     │  │ PART 2            │   │░░Top░░░│    │
  ├───┼──────────────┤  │ (top of obj)      │   └─────────┘    │
3 │   │              │ ─┘                   │                  │
  ├───┼──────────────┤                      │  ═══ SPLICE ═══  │
4 │   │ (Gap/Cleared)│              Combine │                  │
  ├───┼──────────────┤              ══════► │  PART 1 (bottom) │
5 │   │              │                      │   ┌─────────┐    │
  ├───┼──────────────┤                      │   │░Object░│    │
6 │   │              │                      │   │░Bottom░│    │
  ├───┼──────────────┤                      │   │░░░░░░░░░│    │
7 │ ◄─┼─ end_y       │ ─┐                   │   └─────────┘    │
  ├───┼──────────────┤  │                   │                  │
8 │   │   OBJECT     │  │ PART 1            └──────────────────┘
  ├───┼──────────────┤  │ (bottom of obj)
9 │   │              │ ─┘        Height = (max_height - end_y) + (start_y + 1)
  └───┴──────────────┘                    = (10 - 7) + (2 + 1)
                                          = 3 + 3 = 6 rows

OPERATION (Two-Step):
  part1 = buffer[end_offset_y:, :]      # bottom to buffer end
        = buffer[7:10, :]                # Rows 7,8,9 (3 rows)

  part2 = buffer[:start_offset_y+1, :]  # buffer start to top
        = buffer[0:3, :]                 # Rows 0,1,2 (3 rows)

  object_histogram = vstack([part1, part2])  # Stack vertically

  # Clear both parts
  buffer[7:10, :] = 0   # Clear bottom part
  buffer[0:3, :] = 0    # Clear top part

WRAPAROUND EXPLANATION:
  The object was written starting at position 7. As the buffer offset
  decreased (7→6→5→...→0), it wrapped to position 9, then 8, etc.
  When we finally cut, the top is at position 2, bottom at position 7.
```

**Implementation (from `accumulator.py:365-381`):**
```python
def get_histogram_object(self, start_offset_y, end_offset_y):
    value = 0  # Always clear with zero
    if start_offset_y < end_offset_y:
        # Wraparound case
        part1 = self.histogram_buffer[end_offset_y:, :].copy()
        part2 = self.histogram_buffer[:start_offset_y + 1, :].copy()
        object_histogram = cp.vstack([part1, part2])

        self.histogram_buffer[end_offset_y:, :] = value
        self.histogram_buffer[:start_offset_y + 1, :] = value
    else:
        # Normal case
        object_histogram = self.histogram_buffer[end_offset_y:start_offset_y + 1, :].copy()
        self.histogram_buffer[end_offset_y:start_offset_y + 1, :] = value

    return object_histogram
```

### Output Shape

The extracted histogram has shape:
```
height_obj = |start_offset_y - end_offset_y| mod max_height
width_obj  = width

Result: (height_obj, width_obj) array
```

---

## Clearing Operations

### Purpose

Clear gaps between objects to prevent event contamination from:
- Conveyor belt surface
- Noise between objects
- Residual events from previous objects

### Clear Region Calculation

```
y_clear_start = y_prev_obj + obj_margin_pixel
y_clear_end   = y_current_end
```

Where:
- `y_prev_obj` = Top coordinate of previous object
- `obj_margin_pixel` = Safety margin (typically 5-10 pixels)
- `y_current_end` = Bottom coordinate of current object

**Execution Condition:**
```
if pre_obj_ev_y ≠ start_offset_y:
    clear_start_y = (pre_obj_ev_y + obj_margin_pixel) % max_height
    accumulator.clear_region(clear_start_y, end_offset_y)
```

**Implementation (from `histogram_processor.py:579-582`):**
```python
if pre_obj_ev_y != start_offset_y:
    clear_start_y = (pre_obj_ev_y + self.obj_margin_pixel) % self.accumulator.max_height
    self.accumulator.clear_region(clear_start_y, end_offset_y)
    logger.info(f"Cleared gap region from Y={clear_start_y} to Y={end_offset_y}")
```

### Clear Region Implementation

Similar to cutting, clearing handles wraparound.

**Implementation (from `accumulator.py:393-410`):**
```python
def clear_region(self, start_offset_y, end_offset_y):
    """
    Clear histogram region from start_offset_y to end_offset_y (inclusive)
    Handles circular buffer wraparound correctly
    """
    if start_offset_y < end_offset_y:
        # Wraparound case: clear two parts
        self.histogram_buffer[end_offset_y:, :] = 0      # Bottom part
        self.histogram_buffer[:start_offset_y + 1, :] = 0  # Top part
    else:
        # Normal case: single contiguous region
        self.histogram_buffer[end_offset_y:start_offset_y + 1, :] = 0
```

### Clearing Strategy Diagram

```
Time ────────────────────────────────────►
Buffer Y-axis (moving downward)

┌─────────────────┐
│  Previous Obj   │ ← pre_obj_ev_y
├─────────────────┤
│  CLEAR MARGIN   │ ← clear_start_y = pre_obj_ev_y + obj_margin_pixel
│                 │
│  CLEAR REGION   │ ← Gap between objects
│                 │
├─────────────────┤ ← end_offset_y (bottom of current obj)
│  Current Obj    │
│  (EXTRACT)      │
├─────────────────┤ ← start_offset_y (top of current obj)
│  Future Events  │
└─────────────────┘
```

### Complete Multi-Object Scenario

```
═══════════════════════════════════════════════════════════════════════════
         COMPLETE OBJECT PROCESSING WITH CLEARING OPERATIONS
═══════════════════════════════════════════════════════════════════════════

TIMELINE:  t₀        t₁        t₂        t₃        t₄        t₅
           │         │         │         │         │         │
OBJECTS:   │ Obj 1  │  Obj 2  │         │  Obj 3  │         │
           │ ═════  │  ═════  │  (gap)  │  ═════  │  (gap)  │
           │         │         │         │         │         │

CIRCULAR BUFFER STATE AT t₅ (After Processing Objects 1 & 2):

Y-Index    Content               Operation         Notes
═══════════════════════════════════════════════════════════════════
   0       [          ]
   ...     [          ]
  100  ┐   [          ]
       │   [  Gap     ]         ◄─── WILL CLEAR   From prev obj
  110 ─┘   [          ]
       ┐
  120  │   [██████████]                           Obj 3 bottom
       │   [█ Object █]         ◄─── WILL EXTRACT (current obj)
  180  │   [█   3    █]
       │   [██████████]
  200 ─┘   [          ]                           Obj 3 top

  210      [          ]         ◄─── Current write position
  ...      [          ]

  500  ┐   [          ]         Already cleared
       │   [          ]         (was Obj 2)
  600 ─┘   [          ]

  700  ┐   [          ]         Already cleared
       │   [          ]         (was Obj 1)
  800 ─┘   [          ]

 4095      [          ]
═══════════════════════════════════════════════════════════════════

STEP-BY-STEP PROCESSING OF OBJECT 3:

1. Calculate Coordinates:
   ┌────────────────────────────────────────────────────────┐
   │  pre_obj_ev_y   = 600  (top of Obj 2)                 │
   │  start_offset_y = 200  (top of Obj 3)                 │
   │  end_offset_y   = 120  (bottom of Obj 3)              │
   │  obj_margin_px  = 10                                   │
   └────────────────────────────────────────────────────────┘

2. Check if Clearing Needed:
   ┌────────────────────────────────────────────────────────┐
   │  if pre_obj_ev_y ≠ start_offset_y:  (600 ≠ 200)      │
   │      ✓ YES → Need to clear gap                        │
   └────────────────────────────────────────────────────────┘

3. Calculate Clear Region:
   ┌────────────────────────────────────────────────────────┐
   │  clear_start_y = (600 + 10) % 4096 = 610              │
   │  clear_end_y   = 120                                   │
   │                                                         │
   │  Gap Region: Y=120 to Y=610                           │
   │  Gap Height: 490 pixels                                │
   └────────────────────────────────────────────────────────┘

4. Execute Operations:
   ┌────────────────────────────────────────────────────────┐
   │  A. EXTRACT Object 3:                                  │
   │     obj_histogram = buffer[120:201, :]  (81 rows)     │
   │     buffer[120:201, :] = 0              (clear it)    │
   │                                                         │
   │  B. CLEAR Gap:                                         │
   │     buffer[120:611, :] = 0              (491 rows)    │
   │     (This overlaps with object clear, which is OK)    │
   └────────────────────────────────────────────────────────┘

5. Result - Buffer After Processing:
   ┌────────────────────────────────────────────────────────┐
   │  Y=0   to Y=120:  [ Cleared / Future events ]         │
   │  Y=120 to Y=610:  [ ████ CLEARED ████ ]               │
   │  Y=610 to Y=4095: [ Old data (will be overwritten) ]  │
   └────────────────────────────────────────────────────────┘

6. Export to Next Stage:
   ┌────────────────────────────────────────────────────────┐
   │  normal_queue.put((obj_data_3, obj_histogram))        │
   │                                                         │
   │  obj_histogram.shape = (81, 1280)                     │
   │  obj_data_3.obj_id   = 3                              │
   └────────────────────────────────────────────────────────┘

WHY CLEARING IS IMPORTANT:
┌─────────────────────────────────────────────────────────────┐
│  Without clearing, gaps would accumulate:                   │
│  • Noise from conveyor belt surface                        │
│  • Stray events between objects                            │
│  • Residual events from previous objects                   │
│                                                             │
│  These would contaminate future object histograms!         │
└─────────────────────────────────────────────────────────────┘
```

---

## Edge Cases and Wraparound

### 1. Timestamp Wraparound

**Problem:** Integer overflow if timestamps exceed `UINT64_MAX`

**Detection:**
```python
if end_us >= start_us:
    duration_us = end_us - start_us
else:
    logger.warning("Timestamp wrap-around detected")
    duration_us = 0
```

**Implementation (from `histogram_processor.py:590-597`):**
```python
@staticmethod
def _calculate_duration_from_us(end_us: float, start_us: float) -> float:
    if end_us >= start_us:
        duration_us = end_us - start_us
    else:
        logger.warning(
            f"Timestamp wrap-around detected: end_us ({end_us}) < start_us ({start_us})")
        duration_us = 0
    return float(duration_us)
```

### 2. Buffer Boundary Wraparound

**Modulo Arithmetic:**
```python
circular_offset_y = int(y_cumulative) % max_height

# Ensure positive result
if circular_offset_y < 0:
    circular_offset_y += max_height
```

**Critical in CUDA Kernel (from `accumulator.py:172-173`):**
```c
int y_final = (circular_offset_y + y_final_raw) % hist_max_height;
if (y_final < 0) y_final += hist_max_height;
```

### 3. Zero-Height Objects

**Validation:**
```python
if obj_ir_us <= 0 or calculated_height <= 0:
    logger.warning(f"Skipping object {obj_id} due to invalid height")
    return
```

**Implementation (from `histogram_processor.py:548-553`):**
```python
if obj_ir_us <= 0 or calculated_height <= 0:
    logger.warning(
        f"Skipping object {obj_id} due to invalid duration or height. "
        f"Duration(us): {obj_ir_us}, Height(px): {calculated_height}"
    )
    return
```

### 4. Objects Spanning Multiple Buffer Cycles

**Problem:** If `obj_height > max_height`, object wraps multiple times

**Mitigation:**
- Choose `max_height` large enough: `max_height ≥ 2 × max_expected_obj_height`
- Typical: `max_height = 4096`, `max_obj_height ≈ 1200`

---

## Implementation Details

### Complete Object Processing Flow

```
1. IR START received
   └─► Translate IR time to EVS time
       └─► Store t_EVS_start

2. Events accumulate
   └─► CUDA kernel adds to histogram_buffer
       └─► Motion compensation applied

3. IR END received
   └─► Translate IR time to EVS time
       └─► Store t_EVS_end

4. Wait for object to leave POV
   └─► Check: (t_EVS_end + ir_pov_diff + pov_duration) < t_current
       └─► If true, proceed to cut

5. Calculate timestamps
   ├─► t_cut_start = t_EVS_end + ir_pov_diff
   ├─► t_cut_end = t_cut_start + (t_EVS_end - t_EVS_start)
   └─► t_clear_start = t_prev_end + ir_pov_diff

6. Calculate Y coordinates
   ├─► y_start = get_offset_circle_offset_y(t_cut_start)
   ├─► y_end = get_offset_circle_offset_y(t_cut_end)
   └─► y_clear = get_offset_circle_offset_y(t_clear_start)

7. Extract histogram
   └─► object_histogram = get_histogram_object(y_start, y_end)
       └─► Handles wraparound automatically

8. Clear gap
   └─► if y_clear ≠ y_start:
       └─► clear_region(y_clear + margin, y_end)

9. Export
   └─► normal_queue.put((obj_data, object_histogram))
```

### Key Data Structures

#### ObjectData
```python
class ObjectData:
    obj_id: int                    # Unique object identifier
    obj_ir_t1: Optional[int]       # IR START time (μs)
    obj_ir_t2: Optional[int]       # IR END time (μs)
    ev_obj_ir_t1: Optional[int]    # Translated EVS START time (μs)
    ev_obj_ir_t2: Optional[int]    # Translated EVS END time (μs)
    pre_obj_event_us: int          # Previous object's END time (for gap clearing)
    n_events: int                  # Total event count for this object
```

#### HistogramAccumulator State
```python
class HistogramAccumulator:
    histogram_buffer: cp.ndarray           # (max_height, width) GPU array
    last_timestamp_us: int                 # Last processed timestamp
    circular_offset_y: int                 # Current buffer write position
    cumulative_y_offset_px: float          # Precise cumulative offset
    time_us_per_pixel: float               # Speed calibration constant
    correction_speed_params: float         # Speed correction factor
```

### CUDA Kernel Integration

The cutting operation integrates with GPU processing:

**GPU Processing Pipeline Visualization:**
```
═══════════════════════════════════════════════════════════════════════════
                      GPU HISTOGRAM ACCUMULATION PIPELINE
═══════════════════════════════════════════════════════════════════════════

CPU SIDE:                           GPU SIDE:
                                    ┌──────────────────────────────────┐
Events (NumPy)                      │  CUDA Kernel Execution           │
  ├─ x[N]                           │                                  │
  ├─ y[N]                           │  Per-Thread Processing:          │
  ├─ p[N]                           │  (256 threads/block)             │
  └─ t[N]                           │                                  │
     │                              │  ┌────────────────────────────┐  │
     │ Transfer (H2D)               │  │ 1. Read event (x,y,p,t)    │  │
     ▼                              │  └────────────────────────────┘  │
┌─────────────────┐                │               ▼                  │
│ Pinned Memory   │  ═══════════►  │  ┌────────────────────────────┐  │
│ (Page-Locked)   │                │  │ 2. LUT Lookup              │  │
└─────────────────┘                │  │    (x,y) → (x',y')         │  │
                                   │  │    Intrinsic + Perspective │  │
Double Buffering:                  │  └────────────────────────────┘  │
┌──────┬──────┐                    │               ▼                  │
│Buf 0 │Buf 1 │                    │  ┌────────────────────────────┐  │
│      │      │                    │  │ 3. Motion Compensation     │  │
│ H2D  │Kernel│                    │  │    Δt = t_current - t_event│  │
└──────┴──────┘                    │  │    y_comp = y' - Δt/T_px   │  │
   ▲      ▲                        │  └────────────────────────────┘  │
   │      │                        │               ▼                  │
   │      └── Async Streams        │  ┌────────────────────────────┐  │
   └── (overlap transfers)         │  │ 4. Circular Buffer Index   │  │
                                   │  │    y_final = (offset_y +   │  │
                                   │  │     y_comp) % max_height   │  │
                                   │  └────────────────────────────┘  │
HISTOGRAM BUFFER (GPU Memory)      │               ▼                  │
═══════════════════════════        │  ┌────────────────────────────┐  │
(max_height × width) float32       │  │ 5. Atomic Histogram Update │  │
                                   │  │    value = (p>0) ? on : off│  │
┌─────────────────────────┐        │  │    atomicAdd(hist[idx],val)│  │
│ Y=0    [...........]    │        │  └────────────────────────────┘  │
│ Y=1    [...........]    │        └──────────────────────────────────┘
│ Y=2    [..███████..]    │ ◄── Events accumulate here
│  ...   [..███████..]    │     (circular buffer continuously fills)
│ Y=N    [..███████..]    │
│  ...   [...........]    │
│ Y=4095 [...........]    │
└─────────────────────────┘
       │
       │ GPU → CPU Transfer (when cutting)
       ▼
┌─────────────────────────┐
│  Extracted Object       │
│  Histogram (CPU/NumPy)  │
└─────────────────────────┘
```

**Histogram Accumulation CUDA Kernel (from `accumulator.py:138-181`):**
```c
extern "C" __global__
void fused_lut_motion_histogram(
    const float* x_in, const float* y_in,
    const float* p_in, const double* t_in,
    const float* x_lut_flat, const float* y_lut_flat,
    float* histogram,
    int n_events, int lut_width, int lut_height,
    int hist_width, int hist_max_height,
    int circular_offset_y,
    double current_timestamp,
    double time_us_per_pixel,
    float on_value, float off_value
) {
    int tid = blockDim.x * blockIdx.x + threadIdx.x;
    if (tid >= n_events) return;

    // Step 1: Read raw event coordinates
    float x_raw = x_in[tid];
    float y_raw = y_in[tid];

    // Step 2: LUT lookup (intrinsic + perspective correction)
    int x_idx = (int)roundf(x_raw);
    int y_idx = (int)roundf(y_raw);

    // Clamp to LUT bounds
    x_idx = max(0, min(x_idx, lut_width - 1));
    y_idx = max(0, min(y_idx, lut_height - 1));

    int lut_flat_idx = y_idx * lut_width + x_idx;
    float x_corrected = x_lut_flat[lut_flat_idx];
    float y_corrected = y_lut_flat[lut_flat_idx];

    if (x_corrected < 0.0f || y_corrected < 0.0f) return;

    // Step 3: Motion compensation
    double time_delta = current_timestamp - t_in[tid];
    float y_motion_compensated = y_corrected - (float)(time_delta / time_us_per_pixel);

    // Step 4: Circular buffer indexing
    int x_final = (int)roundf(x_corrected);
    int y_final_raw = (int)roundf(y_motion_compensated);

    if (x_final < 0 || x_final >= hist_width) return;

    int y_final = (circular_offset_y + y_final_raw) % hist_max_height;
    if (y_final < 0) y_final += hist_max_height;

    // Step 5: Atomic histogram update
    int histogram_idx = y_final * hist_width + x_final;
    float value = (p_in[tid] > 0.5f) ? on_value : off_value;

    atomicAdd(&histogram[histogram_idx], value);
}
```

**Key Performance Features:**
```
┌───────────────────────────────────────────────────────────────┐
│ OPTIMIZATION TECHNIQUES:                                      │
├───────────────────────────────────────────────────────────────┤
│ 1. Fused Kernel                                               │
│    • Combines correction + motion + accumulation              │
│    • Reduces memory bandwidth (no intermediate buffers)       │
│                                                               │
│ 2. Pre-computed LUT                                           │
│    • Intrinsic + perspective transforms pre-calculated        │
│    • 1D lookup instead of complex math per event              │
│                                                               │
│ 3. Double Buffering                                           │
│    • Overlaps H2D transfer with kernel execution              │
│    • Async streams hide transfer latency                      │
│                                                               │
│ 4. Atomic Operations                                          │
│    • Thread-safe histogram updates                            │
│    • Hardware-accelerated on modern GPUs                      │
│                                                               │
│ 5. Circular Buffer on GPU                                     │
│    • No CPU-GPU transfers during accumulation                 │
│    • Transfer only when cutting objects                       │
└───────────────────────────────────────────────────────────────┘
```

**Synchronization Points:**
```
NORMAL OPERATION (Async):          CUTTING OPERATION (Sync):
═══════════════════════════        ═══════════════════════════

Time ───────────────►              Time ───────────────►

Events arrive                      Object ready to cut
  │                                  │
  ├─ H2D Transfer (async)            ├─ SYNCHRONIZE
  │    (Buffer 0)                    │   (wait for GPU)
  │                                  │
  ├─ Kernel Launch (async)           ├─ Get histogram slice
  │    (Buffer 1)                    │   (GPU → CPU transfer)
  │                                  │
  ├─ H2D Transfer (async)            ├─ Clear region
  │    (Buffer 0)                    │   (GPU memset)
  │                                  │
  ⋮  (overlapped)                   ⋮
```

**Key Points:**
- Events are compensated for motion during accumulation
- Circular offset is applied at write time
- Atomic adds handle concurrent writes from multiple threads
- Entire histogram remains on GPU until object is ready to cut
- Synchronization only happens during cutting operations

---

## Performance Considerations

### 1. Memory Layout

**Circular Buffer Size:**
```
Size = max_height × width × sizeof(float32)
     = 4096 × 1280 × 4 bytes
     = 20.97 MB
```

**Optimization:**
- Use `float32` instead of `float64` (2× memory savings)
- Keep buffer GPU-resident (avoid CPU-GPU transfers)

### 2. Copy Operations

**Critical:** When cutting, always use `.copy()` to avoid view references

```python
# CORRECT
object_histogram = self.histogram_buffer[end_y:start_y+1, :].copy()

# WRONG - Creates view, clearing buffer affects extracted histogram
object_histogram = self.histogram_buffer[end_y:start_y+1, :]
```

### 3. Synchronization Points

**GPU Synchronization Required:**
- Before reading buffer fingerprint (debugging)
- Before cutting histogram (ensure all events processed)
- During shutdown (flush pending kernels)

```python
self.accumulator.compute_stream.synchronize()
fingerprint = cp.sum(self.accumulator.histogram_buffer)
```

### 4. Queue Backpressure

**Normal Queue:**
```python
try:
    self.normal_queue.put_nowait((obj_data, object_histogram))
except queue.Full:
    logger.error("Normal queue full - downstream processing too slow")
```

**Mitigation:**
- Increase queue size if objects are small and frequent
- Optimize downstream processing (segmentation)

---

## Formulation Summary

### Core Equations

1. **Time to Space:**
   ```
   Δy_px = (correction_speed_params × Δt_μs) / time_μs_per_pixel
   ```

2. **Circular Offset:**
   ```
   circular_offset_y(t) = ⌊y_cumulative(t₀) - (correction_speed_params × (t - t₀)) / time_μs_per_pixel⌋ mod max_height
   ```

3. **IR to EVS Translation:**
   ```
   t_EVS = t_EVS_anchor + (t_IR - t_IR_anchor)
   ```

4. **Cut Coordinates:**
   ```
   t_cut_start = t_EVS_end + ir_pov_diff
   t_cut_end = t_cut_start + (t_EVS_end - t_EVS_start)

   y_start = get_offset_y(t_cut_start)
   y_end = get_offset_y(t_cut_end)
   ```

5. **Object Height:**
   ```
   h_obj = ⌊(t_IR_end - t_IR_start) / time_μs_per_pixel⌋
   ```

### Parameter Ranges

| Parameter | Typical Value | Unit | Description |
|-----------|---------------|------|-------------|
| `max_height` | 4096 | pixels | Circular buffer height |
| `width` | 1280 | pixels | Histogram width |
| `time_μs_per_pixel` | 800-1200 | μs/px | Conveyor speed calibration |
| `correction_speed_params` | 0.95-1.05 | - | Speed fine-tuning |
| `ir_pov_diff_μs` | 50,000 | μs | IR to camera POV offset |
| `pov_duration_μs` | 100,000 | μs | Time object is visible |
| `obj_margin_pixel` | 5-10 | pixels | Gap clearing margin |

---

## Related Files

- **`app/event_processing/histogram_processor.py`** - Main cutting logic
- **`app/event_processing/base/accumulator.py`** - Circular buffer and offset management
- **`app/core/datatypes.py`** - Data structure definitions
- **`flows/tile/ir_histogram.py`** - Complete workflow integration

---

**Last Updated:** 2025-10-15
**Version:** 1.0
**Author:** EVS Logic Development Team
