from enum import IntEnum, Enum
from typing import Optional, Any


class SensorFilter(IntEnum):
    NONE = 0
    STC = 1
    TRAIL = 2

    @staticmethod
    def of(value: int) -> Optional[Any]:
        for method in SensorFilter:
            if method.value == value:
                return method
        return None


class Delimiter:
    COMMA = ','
    UNDER_SCORE = '_'
    X = 'x'
    LINE = '-'


class HistogramSegment(IntEnum):
    SEGMENT = 0
    REFINED = 1


class CombineMethod:
    MEAN = 'mean'
    MAX = 'max'
    MIN = 'min'
    SUM = 'sum'


class LearnMethod(IntEnum):
    PATCH = 0
    PARALLEL = 1


class Screen:
    SCREEN_A_2_1 = 'A-2-1'
    SCREEN_A_2_2 = 'A-2-2'
    SCREEN_A_3 = 'A-3'
    SCREEN_A_4 = 'A-4'
    SCREEN_A_5 = 'A-5'
    SCREEN_B_1_2 = 'B-1-2'
    SCREEN_B_2 = 'B-2'
    SCREEN_C_2 = 'C-2'
    SCREEN_C_3 = 'C-3'
    SCREEN_D_1 = 'D-1'


class StatusCode:
    ERROR_EXCEPTION = "E001"
    FLAG_SUCCESS = 0
    FLAG_ERROR = 1


class DefectType:
    OK: int = 0
    NG: int = 1


class IRType(IntEnum):
    OBJ = 0
    HIS = 1
    AI = 2


class IRCommand:
    START = 0
    END = 1
    OBJ = 2
    AI = 3


class ObjectCommand(IntEnum):
    START = 0
    RECORD = 1
    END = 2
    TIMEOUT=3


class ProcessingState(Enum):
    WAITING_FOR_ANCHOR = 0
    CALIBRATING = 1
    PROCESSING = 2
    WAITING_FOR_EVS_ANCHOR = 3

class SensorState:
    NOT_RUNNING='Not running'
    RUNNING='Running'

