"""Category definitions for wave data processing."""
from enum import Enum


class ModelScope(Enum):
    Waves = 1
    Ocean = 2
    Atmosphere = 3


class Magnitude(Enum):
    SignWaveHeight = 1
    WaveDirection = 2
    WavePeriod = 3
    WindSpeed = 4
    WindDirection = 5
    CurrentSpeed = 6
    CurrentDirection = 7
    WaterLevel = 8
    AirPressure = 9
    DirectionalStdDev = 10


class WaveSource(Enum):
    WindSea = 1
    Swell = 2
    Combined = 3


class WaveFeature(Enum):
    Mean = 1
    Peak = 2
    ZeroCrossing = 3


class WindHeight(Enum):
    Ten = 1
    Hundred = 2
