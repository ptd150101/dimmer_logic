from typing import Dict, Any

from app.config.base import BaseSettings


class SpeedSettings(BaseSettings):

    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)

    @property
    def top_points(self):
        return self.settings.get("top_points", [])

    @property
    def speed(self):
        return self.settings.get('speed', {})

    @property
    def speed_x(self):
        return self.speed.get('speed_x', 0)

    @property
    def speed_y(self):
        return self.speed.get('speed_y', 0)

    @property
    def pixel_y(self):
        return self.speed.get('pixel_y', 0)
