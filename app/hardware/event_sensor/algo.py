"""
Sensor Algo with ActiveFilter, STC, Trail
"""
from typing import Optional

from metavision_sdk_base import EventCDBuffer
from metavision_sdk_core import RoiFilterAlgorithm
from metavision_sdk_cv import (
    ActivityNoiseFilterAlgorithm,
    TrailFilterAlgorithm,
    SpatioTemporalContrastAlgorithm
)

from app.core.enums import SensorFilter


class ActivitySTCFilter:
    """
        Activity STC filter.

        This class implements an algorithm for filtering events using different methods.

        Attributes:
            filter_method (SensorFilter): The method for filtering events.
            width (int): The width of the event array.
            height (int): The height of the event array.
            threshold (int): The threshold for the filter algorithms.
            activity_filter (ActivityNoiseFilterAlgorithm): The activity noise filter algorithm.
            stc_filter (SpatioTemporalContrastAlgorithm): The spatio-temporal contrast filter algorithm.
            trail_filter (TrailFilterAlgorithm): The trail filter algorithm.
            activity_buffer (EventCDBuffer): The buffer for the activity filter algorithm.
    """

    def __init__(self,
                 width: int,
                 height: int,
                 threshold: int,
                 filter_method: Optional[SensorFilter] = SensorFilter.NONE,
                 sensor_filter_threshold: int = 0):
        """
        Initializes the ActivitySTCFilter object.
        :param width:  Width of the event array
        :param height:  Height of the event array
        :param threshold:  Threshold for the filter algorithms
        :param filter_method:  Method for filtering events
        :param sensor_filter_threshold:  Threshold for the sensor filter algorithm
        """
        self.filter_method = filter_method
        self.width = width
        self.height = height
        self.threshold = threshold
        self.sensor_filter_threshold = sensor_filter_threshold

        # algo filter
        self.activity_filter = ActivityNoiseFilterAlgorithm(width, height, threshold)
        self.stc_filter = SpatioTemporalContrastAlgorithm(width, height, sensor_filter_threshold)
        self.trail_filter = TrailFilterAlgorithm(width, height, sensor_filter_threshold)

        # Event buffer
        self.activity_buffer = self.activity_filter.get_empty_output_buffer()

    def process_events(self, events, event_buffers):
        """
            Processes a batch of events.

            This function processes a batch of events and filters them using the selected method.

        Args:
            events (EventCDBuffer): The events to be processed.
            event_buffers (EventCDBuffer): The buffer for the filtered events.
        """
        if self.filter_method == SensorFilter.STC:
            self.activity_filter.process_events(events, self.activity_buffer)
            self.stc_filter.process_events(self.activity_buffer, event_buffers)
        elif self.filter_method == SensorFilter.TRAIL:
            self.activity_filter.process_events(events, self.activity_buffer)
            self.trail_filter.process_events(self.activity_buffer, event_buffers)
        else:
            self.activity_filter.process_events(events, event_buffers)

    def setting_filter_method(self, filter_method: int):
        """
        Sets the method for filtering events.

        This function sets the method for filtering events.

        Args:
            filter_method (int): The method for filtering events.
        """
        method = SensorFilter.of(filter_method)
        if method is not None:
            self.filter_method = method

    @staticmethod
    def get_empty_output_buffer():
        """
        Returns an empty event buffer.

        This function returns an empty event buffer that can be used for the filter algorithms.

        Returns:
            EventCDBuffer: An empty event buffer.
        """
        return EventCDBuffer()

    @classmethod
    def init_filter_algo(cls,
                         width: int,
                         height: int,
                         threshold: int,
                         sensor_filter_threshold: int,
                         sensor_filter: int = 0):
        filter_method = SensorFilter.of(sensor_filter)
        if filter_method == SensorFilter.NONE:
            return cls(width, height, threshold, filter_method)
        elif filter_method in [SensorFilter.STC, SensorFilter.TRAIL]:
            return cls(width, height, threshold, filter_method, sensor_filter_threshold)
        else:
            print(f"Not support sensor filter:{sensor_filter}")
            return None


class ROIFilterAlgo(object):
    roi_filter: Optional[RoiFilterAlgorithm] = None

    def __init__(self, roi_data):
        self.roi_filter = RoiFilterAlgorithm(
            x0=roi_data[0],
            y0=roi_data[1],
            x1=roi_data[2],
            y1=roi_data[3]
        )

    @staticmethod
    def get_empty_output_buffer():
        return RoiFilterAlgorithm.get_empty_output_buffer()

    def process_event(self, event, event_buffer):
        self.roi_filter.process_events(event, event_buffer)
