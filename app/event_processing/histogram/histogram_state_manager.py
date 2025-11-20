from typing import Optional

from app.core.datatypes import EventData, HistogramAccumulatorConfig
from app.core.enums import ProcessingState, ObjectCommand
from app.core.loggers import get_app_logger

logger = get_app_logger()


class HistogramStateManager:

    def __init__(self, config: HistogramAccumulatorConfig):
        self.config = config
        self.state = ProcessingState.WAITING_FOR_ANCHOR
        self.skip_calibration = config.skip_calibration

        # State Machine - Both modes start by finding anchor
        if self.skip_calibration:
            self.auto_anchor_mode = True  # Flag to indicate auto anchor mode
            logger.info("🚀 [SKIP_CALIBRATION] Starting in WAITING_FOR_ANCHOR state (auto-anchor mode)")
        else:
            self.auto_anchor_mode = False

        # Calibration variables
        self.is_calibrated = False
        self.just_calibrated = False

        self.calibrating_object_id: Optional[int] = None
        self.t_ir_anchor: Optional[int] = None
        self.t_evs_anchor: Optional[int] = None
        self.calibration_obj_counter = 0
        self.last_calib_obj_id = -1
        self.first_t_ir: Optional[int] = None
        self.first_evs_us: Optional[int] = None

        # Trigger zone (only needed for calibration)
        self._trigger_zone_y_start = 0
        self._trigger_zone_y_end = config.calibration_trigger_zone_height_px
        if not self.skip_calibration:
            self._parse_roi_for_trigger_zone()

    def _parse_roi_for_trigger_zone(self):
        try:
            roi_str = self.config.roi_setting
            offsets_part = roi_str.split('-')[0]
            y_offset = int(offsets_part.split('x')[1])
            self._trigger_zone_y_start = y_offset
            self._trigger_zone_y_end = y_offset + self.config.calibration_trigger_zone_height_px
            logger.info(
                f"[VLS_INIT] Parsing ROI setting: '{roi_str}'. Parsed Y offset: {y_offset}. Trigger zone set to: Y=[{self._trigger_zone_y_start}, {self._trigger_zone_y_end}))")
        except (AttributeError, IndexError, ValueError) as e:
            logger.warning(
                f"Could not parse ROI setting '{getattr(self.config, 'roi_setting', 'N/A')}' due to {e}. Using default trigger zone [0, {self.config.calibration_trigger_zone_height_px})). ")
            self._trigger_zone_y_start = 0
            self._trigger_zone_y_end = self.config.calibration_trigger_zone_height_px

    # ========================================================================
    # CALIBRATION SYSTEM (only used if skip_calibration = False)
    # ========================================================================

    def reset_to_wait_state(self):
        """Resets all calibration and synchronization variables and returns to WAITING_FOR_ANCHOR."""
        logger.info(f"[STATE_CHANGE] {self.state.name} -> WAITING_FOR_ANCHOR. Reason: Resetting.")
        self.state = ProcessingState.WAITING_FOR_ANCHOR
        self.is_calibrated = False
        self.just_calibrated = False
        self.t_ir_anchor = None
        self.t_evs_anchor = None
        self.calibrating_object_id = None
        self.calibration_obj_counter = 0
        self.last_calib_obj_id = -1

    def process_event(self, event_data: EventData, trigger_zone_on_events: int = 0):
        """
        Main entry point to update the state machine based on incoming event data.
        This method directs the data to the correct handler based on the current state.
        """
        if self.state == ProcessingState.WAITING_FOR_ANCHOR:
            if self.auto_anchor_mode:
                self._handle_auto_anchor(event_data)
            else:
                self._handle_waiting_for_anchor(event_data, trigger_zone_on_events)
        elif self.state == ProcessingState.CALIBRATING:
            self._handle_calibrating(event_data)
        elif self.state == ProcessingState.WAITING_FOR_EVS_ANCHOR:
            self._handle_waiting_for_evs_anchor(event_data)

    def _handle_auto_anchor(self, event_data: EventData):
        """
        Auto-anchor mode: Use the first object's START command as anchor point.
        No need to count objects or check trigger zones.
        """
        # Wait for first START command
        if event_data.state == ObjectCommand.START:
            obj_id = event_data.obj_id
            self.calibrating_object_id = obj_id
            self.t_ir_anchor = event_data.obj_ir_time

            logger.debug(
                f"[AUTO_ANCHOR] Using first object (ID: {obj_id}) as anchor.\n"
                f"  - IR Anchor Time: {self.t_ir_anchor}"
            )

            # Move to waiting for EVS anchor
            self.state = ProcessingState.WAITING_FOR_EVS_ANCHOR
            logger.debug(f"[STATE_CHANGE] WAITING_FOR_ANCHOR -> WAITING_FOR_EVS_ANCHOR (auto-anchor mode)")

    def _handle_waiting_for_anchor(self, event_data: EventData, trigger_on_events: int):
        """Waits for the first sign of activity in the trigger zone to start calibration."""
        logger.debug(
            f"[ANCHOR_DEBUG] Checking for activity. trigger_on_events={trigger_on_events}, ACTIVITY_THRESHOLD={self.config.calibration_activity_threshold}")
        if trigger_on_events > self.config.calibration_activity_threshold:
            logger.debug(
                f"[STATE_CHANGE] {self.state.name} -> CALIBRATING. Reason: Activity detected in trigger zone (ON Events > {self.config.calibration_activity_threshold}).")
            self.state = ProcessingState.CALIBRATING

    def _handle_calibrating(self, event_data: EventData):
        """Counts the first N objects and waits for the Nth START command."""
        if event_data.state != ObjectCommand.START:
            return
        if event_data.state == ObjectCommand.START:
            logger.debug(
                f"[CALIB_DEBUG] START command received for ObjID: {event_data.obj_id} with IR time {event_data.obj_ir_time} while in CALIBRATING state.")

        if self.calibration_obj_counter >= self.config.calibration_obj_count:
            logger.debug(f"Already counted enough, ignoring obj {event_data.obj_id}")
            return

        obj_id = event_data.obj_id
        # First
        if self.first_t_ir is None:
            self.first_t_ir = event_data.obj_ir_time
        if self.first_evs_us is None:
            self.first_evs_us = event_data.event_current_us

        if obj_id > self.last_calib_obj_id:
            self.last_calib_obj_id = obj_id
            self.calibration_obj_counter += 1
            logger.debug(
                f"[CALIB_PHASE] Counting calibration object {self.calibration_obj_counter}/{self.config.calibration_obj_count} (ID: {obj_id})")

        if self.calibration_obj_counter == self.config.calibration_obj_count:
            self.calibrating_object_id = obj_id
            self.t_ir_anchor = event_data.obj_ir_time
            logger.debug(
                f"[CALIB_PHASE] IR anchor time set from obj {obj_id}: {self.t_ir_anchor}. Now waiting for corresponding event data.")
            self.state = ProcessingState.WAITING_FOR_EVS_ANCHOR

    def _handle_waiting_for_evs_anchor(self, event_data: EventData):
        """Wait for first event packet of the designated anchor object"""
        if event_data.obj_id == self.calibrating_object_id and event_data.events is not None and len(
                event_data.events) > 0:
            if self.first_t_ir is None:
                # skip calibration
                diff_ir_us = 0
            else:
                diff_ir_us = self.t_ir_anchor - self.first_t_ir
            if self.first_evs_us is None:
                # skip calibration
                diff_evs_us = 0
            else:
                diff_evs_us = event_data.event_current_us - self.first_evs_us

            self.t_evs_anchor = event_data.event_current_us + (diff_ir_us - diff_evs_us)
            self.is_calibrated = True
            self.just_calibrated = True

            mode = "AUTO-ANCHOR" if self.auto_anchor_mode else "CALIBRATION"
            logger.info(f"--- {mode} COMPLETE (using object ID: {self.calibrating_object_id}) ---")
            logger.info(f"   IR Anchor:  {self.t_ir_anchor}")
            logger.info(f"   EVS Anchor: {self.t_evs_anchor}")
            logger.info(f"[STATE_CHANGE] {self.state.name} -> PROCESSING.")
            self.state = ProcessingState.PROCESSING

    # ========================================================================
    # TIME TRANSLATION (different behavior based on skip_calibration)
    # ========================================================================

    def translate_ir_to_evs_time(self, ir_time_us: float) -> float:
        """
        Translate IR timestamp to EVS timestamp using anchor points.
        Works for both calibration and auto-anchor modes.
        """
        if self.t_ir_anchor is None or self.t_evs_anchor is None:
            logger.warning("Cannot translate time: anchors not set yet")
            return ir_time_us

        delta_from_anchor_ir = ir_time_us - self.t_ir_anchor
        translated_evs_time = self.t_evs_anchor + delta_from_anchor_ir

        return translated_evs_time
