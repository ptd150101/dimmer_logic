import os.path
import traceback

from metavision_core.event_io import EventsIterator, LiveReplayEventsIterator, is_live_camera
from metavision_sdk_core import PeriodicFrameGenerationAlgorithm
from metavision_sdk_base import EventCDBuffer
from metavision_sdk_cv import AntiFlickerAlgorithm, SpatioTemporalContrastAlgorithm
from metavision_sdk_ui import EventLoop, BaseWindow, MTWindow, UIKeyEvent, UIAction
import argparse
import cv2
import numpy as np

from app.core.enums import Screen, StatusCode
from app.core.loggers import get_app_logger
from app.pipe.pipe_utils import get_pipe_client
from app.utils import img_utils
logger = get_app_logger()

def parse_args():
    """Parses command-line arguments."""
    parser = argparse.ArgumentParser(description='Metavision Sensor Pose Alignment Tool.',
                                     formatter_class=argparse.ArgumentDefaultsHelpFormatter)

    parser.add_argument(
        '--mode', type=str, choices=['save', 'align'], required=True,
        help="Operation mode: 'save' (Save reference pose) or 'align' (Align to saved pose)")

    parser.add_argument(
        '--pose_file', type=str,
        required=True,
        help="File path to save/load the reference pose (4 corner coordinates)")

    parser.add_argument(
        '--tolerance', type=int, default=10,
        help="Pixel tolerance for alignment (average distance between corners) in 'align' mode")

    parser.add_argument(
        '-i', '--input-event-file', dest='event_file_path', default="",
        help="Path to the input event file (RAW or HDF5). If none, uses live stream from camera.")

    parser.add_argument(
        '--delta_t',  type=int, default=250000,
        help="Event accumulation time interval (us).")

    parser.add_argument(
        '--fps', dest='fps', type=float, default=4.0,
        help="Display FPS")

    parser.add_argument(
        '--diff_thresh_us', type=int, default=8000,
        help='Time difference threshold (us) for AntiFlickerAlgorithm (diff_thresh_us)'
    )
    parser.add_argument(
        '--stc_threshold', dest='stc_threshold', type=int, default=60000,
        help='Threshold for SpatioTemporalContrastAlgorithm (threshold) in us. (Default 60000us = 60ms)'
    )
    parser.add_argument(
        '--filter_length', type=int, default=6,
        help='Number of consecutive activations to detect a flickering pattern for AntiFlickerAlgorithm'
    )
    parser.add_argument(
        '--min_freq', type=int, default=50,
        help='Minimum frequency for detection (Hz)'
    )
    parser.add_argument(
        '--max_freq', type=int, default=100,
        help='Maximum frequency for detection (Hz)'
    )
    parser.add_argument(
        '--min_area', dest='min_area', type=int, default=1000,
        help='Minimum contour area (in pixels) to be considered a valid detection. (Default: 1000)'
    )
    parser.add_argument(
        '--cut_trail', type=bool, default=True,
        help='whether to cut off all following events until a polarity change is detected'
    )

    args = parser.parse_args()
    return args


def sort_corners(corners_in):
    corners = corners_in.reshape(4, 2)

    corners = corners[np.argsort(corners[:, 1])]
    top_corners = corners[:2]
    bottom_corners = corners[2:]
    top_corners = top_corners[np.argsort(top_corners[:, 0])]
    bottom_corners = bottom_corners[np.argsort(bottom_corners[:, 0])]

    return np.array([top_corners[0], top_corners[1], bottom_corners[1], bottom_corners[0]])


def main(client):
    """ Main function """
    if client:
        client.send(
            screen=Screen.SCREEN_A_5,
            status_code="D028"
        )
    args = parse_args()
    logger.info(
        "Metavision Sensor Pose Alignment Tool ---"
        f"Mode: {args.mode.upper()}\n"
        f"Frequency Detection: {args.min_freq}Hz - {args.max_freq}Hz (AFK Length: {args.filter_length}) \n"
        f"AFK Difference Threshold: {args.diff_thresh_us}us \n"
        f"STC Threshold: {args.stc_threshold}us ({args.stc_threshold / 1000.0}ms) \n"
        f"Delta-t (Accumulation): {args.delta_t}us ({args.delta_t / 1000.0}ms) \n"
        f"Display FPS: {args.fps} \n"
        f"Minimum Area: {args.min_area} pixels \n"
        "Using set_colors (ON=White, OFF=White, Background=Black). \n"
        "Using cv2.approxPolyDP for deformable shape detection."
    )

    font_face = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.7
    thickness = 3
    color_txt = (0, 255, 255)
    color_box_ok = (0, 255, 0)
    color_box_ng = (0, 0, 255)
    color_box_ref = (255, 255, 0)
    color_box_det = (255, 0, 255)

    mv_iterator = EventsIterator(input_path=args.event_file_path, delta_t=args.delta_t)
    height, width = mv_iterator.get_size()

    detection_antiflicker = AntiFlickerAlgorithm(
        width, height,
        filter_length=args.filter_length,
        min_freq=args.min_freq,
        max_freq=args.max_freq,
        diff_thresh_us=args.diff_thresh_us
    )
    detection_stc = SpatioTemporalContrastAlgorithm(
        width, height,
        threshold=args.stc_threshold,
        cut_trail=args.cut_trail
    )
    buf_afk = EventCDBuffer()
    buf_stc = EventCDBuffer()

    frame_gen = PeriodicFrameGenerationAlgorithm(sensor_width=width, sensor_height=height, fps=args.fps)

    frame_gen.set_colors((0, 0, 0), (255, 255, 255), (255, 255, 255))

    if not is_live_camera(args.event_file_path):
        mv_iterator = LiveReplayEventsIterator(mv_iterator)

    reference_corners_sorted = None
    current_detected_corners = None
    pose_file_path = args.pose_file
    max_area_threshold = width * height * 0.95

    morph_close_kernel = np.ones((15, 15), np.uint8)

    if args.mode == 'align':
        try:
            loaded_corners = np.load(pose_file_path)
            if loaded_corners.shape == (4, 2):
                reference_corners_sorted = loaded_corners
                print(f"SUCCESS: Successfully loaded reference pose from: {pose_file_path}")
            else:
                print(
                    f"ERROR: Pose file '{pose_file_path}' has an incorrect shape. Expected (4, 2), got {loaded_corners.shape}")
                return
        except FileNotFoundError:
            print(f"ERROR: Reference pose file not found: {pose_file_path}")
            print("Please run with '--mode save' first to create the reference pose.")
            return
        except Exception as e:
            print(f"ERROR loading pose file: {e}")
            return
    else:
        print("Running in SAVE mode. Detecting rectangle...")
        print("Press 'S' to save current pose.")

    with MTWindow(title="Metavision Sensor Pose Alignment Tool", width=width, height=height,
                  mode=BaseWindow.RenderMode.BGR) as window:

        def frame_cb(ts, frame):
            nonlocal current_detected_corners, reference_corners_sorted

            current_frame_gray = cv2.cvtColor(frame,
                                              cv2.COLOR_BGR2GRAY)

            ret, binary_image = cv2.threshold(current_frame_gray, 1, 255, cv2.THRESH_BINARY)

            cleaned_image = cv2.morphologyEx(binary_image, cv2.MORPH_CLOSE,
                                             morph_close_kernel)

            contours, _ = cv2.findContours(cleaned_image, cv2.RETR_LIST,
                                           cv2.CHAIN_APPROX_SIMPLE)

            current_detected_corners = None
            debug_message = ""

            if contours:
                valid_contours = []
                for cnt in contours:
                    area = cv2.contourArea(cnt)

                    if area >= args.min_area and area < max_area_threshold:
                        valid_contours.append(cnt)

                if not valid_contours:
                    debug_message = f"Detection failed: No valid contour found (check min_area: {args.min_area})"
                else:
                    largest_contour = max(valid_contours,
                                          key=cv2.contourArea)

                    epsilon = 0.02 * cv2.arcLength(largest_contour,
                                                   True)
                    approx_corners = cv2.approxPolyDP(largest_contour, epsilon,
                                                      True)

                    if len(approx_corners) == 4:
                        current_detected_corners = approx_corners
                    else:
                        debug_message = f"Detection failed: Found {len(approx_corners)} corners (expected 4)"

            else:
                debug_message = "Detection failed: No contours found"

            display_frame = frame.copy()

            if args.mode == 'align' and reference_corners_sorted is not None:
                if current_detected_corners is not None:
                    sorted_current = sort_corners(current_detected_corners)
                    distances = np.linalg.norm(reference_corners_sorted - sorted_current, axis=1)
                    avg_distance = np.mean(distances)

                    if avg_distance <= args.tolerance:
                        draw_color = color_box_ok
                        text = f"OK (Dist: {avg_distance:.1f} px)"
                    else:
                        draw_color = color_box_ng
                        text = f"NG (Dist: {avg_distance:.1f} px)"

                    cv2.polylines(display_frame, [current_detected_corners], True, draw_color, thickness,
                                  cv2.LINE_AA)
                    cv2.putText(display_frame, text, (10, 60), font_face,
                                font_scale, draw_color, thickness,
                                cv2.LINE_AA)

                cv2.polylines(display_frame, [reference_corners_sorted.astype(int)], True, color_box_ref, 1,
                              cv2.LINE_AA)

            elif args.mode == 'save':
                if current_detected_corners is not None:
                    cv2.polylines(display_frame, [current_detected_corners], True, color_box_det, thickness,
                                  cv2.LINE_AA)

                cv2.putText(display_frame, "Press 'S' to SAVE pose", (10, 90), font_face, font_scale, color_txt,
                            thickness, cv2.LINE_AA)

            mode_text = f"MODE: {args.mode.upper()}"
            cv2.putText(display_frame, mode_text, (10, 30), font_face, font_scale, color_txt, thickness,
                        cv2.LINE_AA)

            if debug_message:
                cv2.putText(display_frame, debug_message, (10, height - 30), font_face,
                            font_scale, color_box_ng, thickness,
                            cv2.LINE_AA)

            window.show_async(display_frame)

        frame_gen.set_output_callback(frame_cb)

        def keyboard_cb(key, scancode, action, mods):
            nonlocal current_detected_corners, pose_file_path
            if action != UIAction.RELEASE:
                return

            if key == UIKeyEvent.KEY_ESCAPE or key == UIKeyEvent.KEY_Q:
                window.set_close_flag()

            if args.mode == 'save' and key == UIKeyEvent.KEY_S:
                if current_detected_corners is not None:
                    name_file_pose = f"pose_{img_utils.get_name_with_time()}.npy"
                    pose_file_path_result = os.path.join(pose_file_path, name_file_pose)
                    sorted_corners_to_save = sort_corners(current_detected_corners)
                    np.save(pose_file_path_result, sorted_corners_to_save)
                    if client:
                        client.send(
                            screen=Screen.SCREEN_A_5,
                            data=pose_file_path_result,
                            status_code="D029"
                        )
                    print(f"SUCCESS: Saved reference pose to {pose_file_path_result}")
                    print(f"Coordinates (float) (TL, TR, BR, BL): {sorted_corners_to_save.tolist()}")
                else:
                    print(
                        "SAVE FAILED: Currently no valid 4-corner shape detected.")

        window.set_keyboard_callback(keyboard_cb)

        for evs in mv_iterator:
            if evs.size == 0:
                continue

            EventLoop.poll_and_dispatch()

            detection_antiflicker.process_events(evs, buf_afk)
            detection_stc.process_events(buf_afk, buf_stc)
            frame_gen.process_events(buf_stc)

            if window.should_close():
                break

    if client:
        client.send(
            screen=Screen.SCREEN_A_5,
            status_code="D030"
        )
        client.close()

if __name__ == "__main__":
    pipe_client = get_pipe_client()
    try:
        main(pipe_client)
    except Exception as ex:
        logger.error(f"Error: {ex}")
        traceback.print_exc()
        if pipe_client:
            pipe_client.send(
                screen=Screen.SCREEN_A_5,
                status_code=StatusCode.ERROR_EXCEPTION,
                message=str(ex)
            )
    finally:
        logger.info("Done")
