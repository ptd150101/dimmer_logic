# viewer_shm.py
import struct
import time
import numpy as np
import cv2
from multiprocessing import shared_memory

# DEBUG_GEMINI_MOD_003: START - Configuration for multiple SHM views
# --- Configuration ---
# Map keyboard keys to SHM names and friendly display names
SHM_CONFIG = {
    '1': {"name": "evs_hist_shm", "desc": "Main Histogram"},
    '2': {"name": "debug_shm_pre_cut_histogram", "desc": "Pre-Cut Histogram"},
    '3': {"name": "debug_mask_shm_1_candidate", "desc": "Step 1: Candidate Mask"},
    '4': {"name": "debug_mask_shm_1a_opened", "desc": "Step 2: Opened Mask"},
    '5': {"name": "debug_mask_shm_2_final_labels", "desc": "Step 3: Final Labels"},
    '6': {"name": "debug_mask_shm_3_sealed", "desc": "Step 4: Sealed Mask"},
    '7': {"name": "debug_mask_shm_4_filled", "desc": "Step 5: Filled Mask"},
}

INITIAL_WINDOW_HEIGHT = 900
INITIAL_WINDOW_WIDTH = 300
WINDOW_NAME = "SHM Viewer"
HEADER_FORMAT = "<IIBQ"  # w(uint32), h(uint32), dtype(uint8), seq(uint64)
HEADER_STRUCT = struct.Struct(HEADER_FORMAT)

# --- New: Discrete Zoom Levels ---
ZOOM_LEVELS = [0.125, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0]

# --- State Management for Pan and Zoom ---
view_state = {
    'zoom': 1.0,
    'zoom_level_index': ZOOM_LEVELS.index(1.0),  # Start at 1.0x zoom
    'center_y': 0,
    'panning': False,
    'pan_start_y': 0,
    'pan_start_center_y': 0
}
# DEBUG_GEMINI_MOD_003: END

def dtype_from_code(code):
    if code == 1: return np.uint8
    if code == 2: return np.uint16
    if code == 3: return np.float32
    raise ValueError(f"Unknown dtype code: {code}")

def mouse_callback(event, x, y, flags, param):
    """Handles mouse events for panning and zooming."""
    global view_state

    if event == cv2.EVENT_LBUTTONDOWN:
        view_state['panning'] = True
        view_state['pan_start_y'] = y
        view_state['pan_start_center_y'] = view_state['center_y']

    elif event == cv2.EVENT_MOUSEMOVE:
        if view_state['panning']:
            dy = y - view_state['pan_start_y']
            view_state['center_y'] = view_state['pan_start_center_y'] - (dy / view_state['zoom'])

    elif event == cv2.EVENT_LBUTTONUP:
        view_state['panning'] = False

    elif event == cv2.EVENT_MOUSEWHEEL:
        old_zoom = view_state['zoom']
        current_index = view_state['zoom_level_index']

        # --- Modified: Step-based zoom ---
        if flags > 0:  # Zoom in
            new_index = min(len(ZOOM_LEVELS) - 1, current_index + 1)
        else:  # Zoom out
            new_index = max(0, current_index - 1)

        if new_index != current_index:
            view_state['zoom_level_index'] = new_index
            view_state['zoom'] = ZOOM_LEVELS[new_index]

            # --- Zoom centered on the mouse pointer (logic remains the same) ---
            try:
                window_h = cv2.getWindowImageRect(WINDOW_NAME)[3]
                if window_h > 0:
                    y_in_source_before_zoom = view_state['center_y'] - (window_h / 2 - y) / old_zoom
                    view_state['center_y'] = y_in_source_before_zoom + (window_h / 2 - y) / view_state['zoom']
            except cv2.error:
                pass

# DEBUG_GEMINI_MOD_003: START - Main function modified for multi-SHM support
def main():
    print("Viewer starting. Controls:")
    for key, config in SHM_CONFIG.items():
        print(f"  - '{key}': {config['desc']} ({config['name']})")
    print("\n  - Mouse Wheel: Zoom in/out (in steps)")
    print("  - Left-click & Drag: Pan view")
    print("  - 'r': Reset view")
    print("  - 's': Save 16-bit raw data to PNG")
    print("  - 'q': Quit")

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW_NAME, INITIAL_WINDOW_WIDTH, INITIAL_WINDOW_HEIGHT)
    cv2.setMouseCallback(WINDOW_NAME, mouse_callback)

    active_shm_key = '1'  # Start with the main histogram
    shm_connections = {}
    last_seq_per_shm = {key: -1 for key in SHM_CONFIG}

    # DEBUG_GEMINI_MOD_010: START - Cache for last displayed frames
    last_displayed_frames = {}  # Stores {shm_key: np.ndarray}
    last_displayed_global_min_max = {}  # Stores {shm_key: (min, max)}
    # DEBUG_GEMINI_MOD_010: END

    is_first_frame = True
    # source_img = None # No longer directly used for display, but for reading from SHM
    # global_min, global_max = 0.0, 0.0 # No longer directly used, values stored in cache

    try:
        while True:
            # --- 1. Handle SHM Connection ---
            shm_name = SHM_CONFIG[active_shm_key]['name']
            shm = shm_connections.get(active_shm_key)

            if shm is None:
                try:
                    shm = shared_memory.SharedMemory(name=shm_name)
                    shm_connections[active_shm_key] = shm
                except FileNotFoundError:
                    pass # Handled by display_img logic
                except Exception as e:
                    print(f"An unexpected error occurred while connecting to {shm_name}: {e}")

            # --- 2. Read Data from Active SHM --- (Attempt to get a new frame)
            new_frame_read = False
            current_shm_source_img = None # Holds the image read from SHM in this iteration
            current_shm_global_min = 0.0
            current_shm_global_max = 0.0

            if shm is not None:
                try:
                    buf = shm.buf
                    header_bytes = bytes(buf[:HEADER_STRUCT.size])
                    w, h, dtype_code, seq = HEADER_STRUCT.unpack(header_bytes)
                    last_seq = last_seq_per_shm[active_shm_key]

                    if w > 0 and h > 0 and seq != last_seq:
                        dt = dtype_from_code(dtype_code)
                        payload_size = w * h * np.dtype(dt).itemsize
                        payload = bytes(buf[HEADER_STRUCT.size: HEADER_STRUCT.size + payload_size])
                        current_shm_source_img = np.frombuffer(payload, dtype=dt).reshape((h, w))
                        last_seq_per_shm[active_shm_key] = seq
                        new_frame_read = True

                        current_shm_global_min, current_shm_global_max = float(current_shm_source_img.min()), float(current_shm_source_img.max())

                        # DEBUG_GEMINI_MOD_010: Update cache with new live data
                        last_displayed_frames[active_shm_key] = current_shm_source_img.copy()
                        last_displayed_global_min_max[active_shm_key] = (current_shm_global_min, current_shm_global_max)

                except Exception as e:
                    print(f"Error processing frame from {shm_name}: {e}")
                    # DEBUG_GEMINI_MOD_008: Do not close SHM connection on frame processing error
                    # source_img = None # Clear image to indicate error, but keep connection alive

            # --- 3. Determine image to display (prioritize live, then cache) ---
            display_img = None
            display_h = 0
            display_w = 0
            display_global_min = 0.0
            display_global_max = 0.0

            if new_frame_read:
                # DEBUG_GEMINI_MOD_010: Display the newly read live frame
                display_img = current_shm_source_img
                display_h, display_w = current_shm_source_img.shape
                display_global_min, display_global_max = current_shm_global_min, current_shm_global_max
            elif active_shm_key in last_displayed_frames:
                # DEBUG_GEMINI_MOD_010: Fallback to cached frame if no new live frame
                display_img = last_displayed_frames[active_shm_key]
                display_h, display_w = display_img.shape
                display_global_min, display_global_max = last_displayed_global_min_max[active_shm_key]
            else:
                # No live frame, no cached frame. Display waiting message.
                pass # Handled by the 'else' block below

            # --- 4. Display Logic (using display_img, display_h, display_w, display_global_min, display_global_max) ---
            window_title = f"{SHM_CONFIG[active_shm_key]['desc']} ({active_shm_key})"
            cv2.setWindowTitle(WINDOW_NAME, window_title)

            if display_img is not None:
                try:
                    window_rect = cv2.getWindowImageRect(WINDOW_NAME)
                    window_w, window_h_win = window_rect[2], window_rect[3] # Renamed window_h to window_h_win to avoid conflict with image height 'h'

                    if window_w > 0 and window_h_win > 0:
                        # Use display_h for calculations
                        view_state['center_y'] = max(0, min(display_h, view_state['center_y']))
                        source_view_h = window_h_win / view_state['zoom']
                        source_top = view_state['center_y'] - (source_view_h / 2)
                        source_bottom = source_top + source_view_h
                        source_top_c = max(0, int(source_top))
                        source_bottom_c = min(display_h, int(source_bottom))
                        sub_img = display_img[source_top_c:source_bottom_c, :]

                        if sub_img.size > 0:
                            # For display, normalize to 0-255 uint8 range
                            # Use THRESH_BINARY for masks, otherwise normalize full range
                            if sub_img.dtype == np.uint8:
                                # Convert to BGR to draw colored text
                                vis_sub_bgr = cv2.cvtColor(sub_img, cv2.COLOR_GRAY2BGR)
                                _, vis_sub = cv2.threshold(vis_sub_bgr[:,:,0], 0, 255, cv2.THRESH_BINARY)
                                vis_sub = cv2.cvtColor(vis_sub, cv2.COLOR_GRAY2BGR)
                            elif display_global_max > display_global_min: # Use display_global_min/max
                                vis_sub = ((sub_img - display_global_min) / (display_global_max - display_global_min) * 255).astype(np.uint8)
                                vis_sub = cv2.cvtColor(vis_sub, cv2.COLOR_GRAY2BGR) # Convert to BGR to draw colored text
                            else:
                                vis_sub = sub_img.astype(np.uint8)
                                vis_sub = cv2.cvtColor(vis_sub, cv2.COLOR_GRAY2BGR) # Convert to BGR to draw colored text
                        else:
                            vis_sub = np.zeros((window_h_win, window_w, 3), dtype=np.uint8) # Create a black BGR image

                        vis = cv2.resize(vis_sub, (window_w, window_h_win), interpolation=cv2.INTER_NEAREST)

                        # DEBUG_GEMINI_MOD_006: START - Display coordinate values
                        coord_text = f"{source_top_c}-{source_bottom_c}/{display_h}"
                        cv2.putText(vis, coord_text, (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 1, cv2.LINE_AA) # Blue color (BGR)
                        # DEBUG_GEMINI_MOD_006: END

                        cv2.imshow(WINDOW_NAME, vis)

                except cv2.error:
                    pass # Window might be closed or minimized
            else:
                # Show a black screen with text if no image (live or cached)
                try:
                    window_rect = cv2.getWindowImageRect(WINDOW_NAME)
                    window_w, window_h_win = window_rect[2], window_rect[3]
                    if window_w > 0 and window_h_win > 0:
                        black_screen = np.zeros((window_h_win, window_w, 3), dtype=np.uint8) # Create a black BGR image
                        msg = f"Waiting for {shm_name}..."
                        cv2.putText(black_screen, msg, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                        cv2.imshow(WINDOW_NAME, black_screen)
                except cv2.error:
                    pass # Window is likely closed

            # --- 5. Keyboard Input ---
            key = cv2.waitKey(20) & 0xFF
            if key == ord('q'):
                break
            if key == ord('r'):
                is_first_frame = True
                # DEBUG_GEMINI_MOD_010: Reset view_state for the currently active SHM based on its cached image
                if active_shm_key in last_displayed_frames:
                    cached_h, _ = last_displayed_frames[active_shm_key].shape
                    view_state['center_y'] = cached_h / 2
                else:
                    view_state['center_y'] = 0 # Fallback if no cached image either
                view_state['zoom'] = 1.0
                view_state['zoom_level_index'] = ZOOM_LEVELS.index(1.0)

            if ord('1') <= key <= ord(str(len(SHM_CONFIG))):
                new_key = chr(key)
                if new_key != active_shm_key:
                    active_shm_key = new_key
                    is_first_frame = True # Reset view for new SHM
                    # DEBUG_GEMINI_MOD_009: Reset last_seq for the newly active SHM to force a read
                    last_seq_per_shm[active_shm_key] = -1

            if key == ord('s'):
                # DEBUG_GEMINI_MOD_010: Save logic needs to use display_img and its min/max
                if display_img is not None and display_img.dtype != np.uint8:
                    timestamp = time.strftime("%Y%m%d-%H%M%S")
                    filename = f"shm_save_{SHM_CONFIG[active_shm_key]['name']}_{timestamp}.png"

                    if display_img.dtype == np.float32 and display_global_max > display_global_min:
                        normalized_img = ((display_img - display_global_min) / (display_global_max - display_global_min) * 65535).astype(np.uint16)
                        cv2.imwrite(filename, normalized_img)
                        print(f"Saved 16-bit normalized histogram to {filename}")
                    elif display_img.dtype == np.uint16:
                        cv2.imwrite(filename, display_img) # Save directly if uint16
                        print(f"Saved 16-bit histogram to {filename}")
                    else:
                        print(f"Cannot save, source image is not float32 or uint16. Dtype: {display_img.dtype}")
                else:
                    print("No data to save, or current view is an 8-bit mask.")

            if cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
                break

    except (KeyboardInterrupt, cv2.error):
        pass
    finally:
        print("\nViewer stopping. Closing all SHM connections...")
        for key, shm in shm_connections.items():
            if shm:
                shm.close()
                print(f"Closed connection to '{SHM_CONFIG[key]['name']}'")
        cv2.destroyAllWindows()
        print("Viewer stopped.")
# DEBUG_GEMINI_MOD_003: END

if __name__ == "__main__":
    main()
