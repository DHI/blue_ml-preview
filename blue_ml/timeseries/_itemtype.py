from mikeio import EUMType, ItemInfo
import enum


class QuantityType(enum.Enum):
    Magnitude = 0
    Direction = 1
    VectorComponent = 2

    def __repr__(self):
        return self.name

    @staticmethod
    def _validate(qty):
        if not isinstance(qty, QuantityType):
            raise ValueError(
                f"Quantity type must be a QuantityType enum, not {type(qty)}"
            )

        return True


class ItemType(enum.Enum):
    Undefined = 0
    WaveHeight = 1
    WavePeriod = 2
    PeakWavePeriod = 3
    DirectionalDistribution = 4
    WaveDirection = 5
    WindSpeed = 6
    WindDirection = 7
    CurrentSpeed = 8
    CurrentDirection = 9
    WaterLevel = 10
    VectorX = 11
    VectorY = 12

    def __repr__(self):
        return self.name

    @classmethod
    def parse_from_string(cls, str, break_if_not_found=False):
        # Check if the string is a valid item type
        key_match = [
            k for k in ItemType._member_map_.keys() if str.lower() == k.lower()
        ]
        if len(key_match) > 0:
            return cls[key_match[0]]

        if break_if_not_found:
            raise KeyError(f"{str} not found in ItemType enum")
        return cls.Undefined

    @classmethod
    def parse_from_eum(cls, eum_type, break_if_not_found=False):

        if isinstance(eum_type, int):
            keys = [i for i, j in EUMType._member_map_.items() if eum_type == j.value]
            if len(keys) == 0:
                raise KeyError(f"{eum_type} not found in EUMType enum")
            eum_type = EUMType[keys[0]]
        if isinstance(eum_type, EUMType):
            pass
        if isinstance(eum_type, ItemInfo):
            eum_type = eum_type.type

        if eum_type.name == "Significant_wave_height":
            return cls.WaveHeight
        if eum_type.name == "Wave_period":
            return cls.WavePeriod
        if eum_type.name == "Wave_height":
            return cls.WaveHeight
        if eum_type.name == "Wave_direction":
            return cls.WaveDirection
        if eum_type.name == "Mean_Wave_Direction":
            return cls.WaveDirection
        if eum_type.name == "Directional_Standard_Deviation":
            return cls.DirectionalDistribution

        if eum_type.name == "Wind_speed":
            return cls.WindSpeed
        if eum_type.name == "Wind_Direction":
            return cls.WindDirection
        if eum_type.name == "Wind_Velocity":
            return cls.WindSpeed

        if eum_type.name == "Current_Speed":
            return cls.CurrentSpeed

        if eum_type.name == "Current_Direction":
            return cls.CurrentDirection
        if eum_type.name == "Current_Magnitude":
            return cls.CurrentSpeed

        if eum_type.name == "Water_Level":
            return cls.WaterLevel
        if eum_type.name == "Surface_Elevation":
            return cls.WaterLevel

        if eum_type.name == "Air_Pressure":
            return cls.Undefined
        if eum_type.name == "Temperature":
            return cls.Undefined

        if break_if_not_found:
            raise KeyError(f"{str} not found in ItemType enum")
        return cls.Undefined
