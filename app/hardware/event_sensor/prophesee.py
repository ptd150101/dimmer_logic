""" Sensor class to handle sensor camera """
import ctypes
import os
from typing import Optional, Union, List, Dict

from metavision_core.event_io import EventsIterator, LiveReplayEventsIterator
from metavision_core.event_io.raw_reader import initiate_device
from metavision_hal import DeviceDiscovery, I_ROI

from app.core.constants import DEFAULT_USE_SENSOR


class Sensor:
    """
    Sensor class to handle sensor camera
    """
    device: Optional[DeviceDiscovery] = None
    source: Optional[str] = None
    use_sensor: int = 0

    @staticmethod
    def get_short_path_name(name_file: str) -> str:
        buf = ctypes.create_unicode_buffer(512)
        res = ctypes.windll.kernel32.GetShortPathNameW(name_file, buf, len(buf))
        if res == 0:
            return name_file
        return buf.value

    def load_device(self, source: Optional[str] = None, use_sensor: bool = DEFAULT_USE_SENSOR):
        """
        Load device with source and use_sensor flag
        :param source:  source of device
        :param use_sensor:  flag to use sensor
        """
        if use_sensor and use_sensor not in [0, 1]:
            use_sensor = 1
        if use_sensor == 0:
            source = self.get_short_path_name(source)
        if use_sensor:
            # Using sensor
            local_sensors = self.available_sensor_devices()
            if len(local_sensors) > 0:
                source = local_sensors[0]
            else:
                msg = f"Camera with serial:{input} not exists in system"
                print(msg)

        else:
            if not os.path.exists(source):
                msg = f"Raw file to load not exist in system:{input}"
                print(msg)

        # Set setting for sensor
        self.source = source
        self.use_sensor = use_sensor
        self.device = initiate_device(source, use_sensor)

    def delete_device(self) -> None:
        """
        Delete device if device is running

        :return:None
        """
        del self.device
        self.device = None

    def event_iterations(self, accumulated_time) -> Union[EventsIterator, LiveReplayEventsIterator, None]:
        """
            Get event iteration from device
        :param accumulated_time: accumulated time
        :return: EventsIterator or LiveReplayEventsIterator or None
        """
        if self.device is not None:
            mv_it = EventsIterator.from_device(self.device, delta_t=accumulated_time)
            if not self.use_sensor:
                return LiveReplayEventsIterator(mv_it)
            return mv_it
        return None

    def camera_size(self) -> Union[None, tuple]:
        """
        Get size (width,height) from camera sensor

        :return:
        """
        if self.device is not None:
            geometry = self.device.get_i_geometry()
            if geometry:
                height = geometry.get_height()
                width = geometry.get_width()
                return width, height
        return None

    def set_bias_setting(self, bias_settings: Dict) -> None:
        """
        Setting bias setting to sensor camera
        :param bias_settings:
        :return:
        """
        if self.device is not None and self.use_sensor:
            for (key, value) in bias_settings.items():
                if self.device.get_i_ll_biases() is not None:
                    self.device.get_i_ll_biases().set(key, value)

    def get_bias_setting(self) -> Optional[Dict]:
        """
        Get bias setting from sensor camera
        :return:
        """
        if self.device is not None and self.use_sensor:
            return self.device.get_i_ll_biases().get_all()
        return None

    def set_event_rate_control(self, enable: bool, target_rate: int) -> None:
        """
        Set event rate control to sensor camera
        :param enable: enable flag
        :param target_rate: Target rate
        :return: None
        """
        if self.device is not None and self.use_sensor:
            erc_module = self.device.get_i_event_rate_control()
            if erc_module:
                erc_module.set_enable(enable)
                erc_module.set_cd_event_rate(target_rate)

    def disable_event_rate_control(self) -> None:
        """
        Disable event rate control
        :return: None
        """
        if self.device is not None and self.use_sensor:
            erc_module = self.device.get_i_event_rate_control()
            if erc_module:
                erc_module.set_enable(False)

    def set_window(self, window: I_ROI.Window, enable: bool = True) -> None:
        """
        Set window to sensor camera
        :param window: window to set
        :param enable: enable flag
        :return: None
        """
        if self.device is not None and self.use_sensor:
            roi = self.get_i_roi()
            if roi:
                roi.set_window(window)
                roi.enable(enable)

    def get_i_roi(self) -> Optional[I_ROI]:
        """
        Get I_ROI from sensor camera
        :return: I_ROI of sensor camera
        """
        if self.device is not None and self.use_sensor:
            return self.device.get_i_roi()
        return None

    @staticmethod
    def convert_to_window(points: List[int]) -> I_ROI.Window:
        """
        Convert points to window
        :param points: list of points (x1,y1,x2,y2)
        :return: I_ROI.Window
        """
        x1, y1, x2, y2 = tuple(points)
        window_width = x2 - x1
        window_height = y2 - y1
        return I_ROI.Window(x1, y1, window_width, window_height)

    @staticmethod
    def available_sensor_devices() -> List:
        """
        Get available sensor devices in system
        :return:
        """
        local_camera_serials = DeviceDiscovery.list_local()
        return local_camera_serials
