from enum import Enum


class ModelScope(Enum):
    Waves = 1
    Ocean = 2
    Atmosphere = 3


class Magnitude(Enum):
    Height = 1
    Direction = 2
    Period = 3
    Speed = 4
    WaterLevel = 5
    AirPressure = 6
    DirectionalStdDev = 7


class WaveSource(Enum):
    WindSea = 1
    Swell = 2
    Combined = 3


class WavePeriod(Enum):
    Mean = 1
    Peak = 2
    ZeroCrossing = 3


class WaveDirection(Enum):
    Mean = 1
    Peak = 2


wvs = ModelScope.Waves
atm = ModelScope.Atmosphere
ocn = ModelScope.Ocean

hgt = Magnitude.Height
drc = Magnitude.Direction
prd = Magnitude.Period
spd = Magnitude.Speed
wtl = Magnitude.WaterLevel
arp = Magnitude.AirPressure
dsd = Magnitude.DirectionalStdDev

wnd = WaveSource.WindSea
swl = WaveSource.Swell
tot = WaveSource.Combined

variable_dict = {
    "Air Pressure at Mean Sea Level (P_{Air})": {
        "scope": atm,
        "magnitude": arp,
        "source": None,
    },
    "Current Direction (CD)": {"scope": ocn, "magnitude": drc, "source": None},
    "Current Speed (CS)": {"scope": ocn, "magnitude": spd, "source": None},
    "Directional Standard Deviation (DSD)": {
        "scope": ocn,
        "magnitude": dsd,
        "source": None,
    },
    "Directional Standard Deviation - Swell (DSD_{Swell})": {
        "scope": ocn,
        "magnitude": dsd,
        "source": None,
    },
    "Directional Standard Deviation - Wind-Sea (DSD_{Sea})": {
        "scope": ocn,
        "magnitude": dsd,
        "source": None,
    },
    "Mean Wave Direction (MWD)": {"scope": wvs, "magnitude": drc, "source": tot},
    "Mean Wave Direction - Swell (MWD_{Swell})": {
        "scope": wvs,
        "magnitude": drc,
        "source": swl,
    },
    "Mean Wave Direction - Wind-Sea (MWD_{Sea})": {
        "scope": wvs,
        "magnitude": drc,
        "source": wnd,
    },
    "Mean Wave Period (T_{01})": {"scope": wvs, "magnitude": prd, "source": tot},
    "Mean Wave Period - Swell (T_{01,Swell})": {
        "scope": wvs,
        "magnitude": prd,
        "source": swl,
    },
    "Mean Wave Period - Wind-Sea (T_{01,Sea})": {
        "scope": wvs,
        "magnitude": prd,
        "source": wnd,
    },
    "Peak Wave Direction (PWD)": {"scope": wvs, "magnitude": drc, "source": tot},
    "Peak Wave Direction - Swell (PWD_{Swell})": {
        "scope": wvs,
        "magnitude": drc,
        "source": swl,
    },
    "Peak Wave Direction - Wind-Sea (PWD_{Sea})": {
        "scope": wvs,
        "magnitude": drc,
        "source": wnd,
    },
    "Peak Wave Period (T_{p})": {"scope": wvs, "magnitude": prd, "source": tot},
    "Peak Wave Period - Swell (T_{p,Swell})": {
        "scope": wvs,
        "magnitude": prd,
        "source": swl,
    },
    "Peak Wave Period - Wind-Sea (T_{p,Sea})": {
        "scope": wvs,
        "magnitude": prd,
        "source": wnd,
    },
    "Sign. Wave Height (H_{m0})": {"scope": wvs, "magnitude": hgt, "source": tot},
    "Sign. Wave Height - Swell (H_{m0,Swell})": {
        "scope": wvs,
        "magnitude": hgt,
        "source": swl,
    },
    "Sign. Wave Height - Wind-Sea (H_{m0,Sea})": {
        "scope": wvs,
        "magnitude": hgt,
        "source": wnd,
    },
    "Water Level (WL)": {"scope": ocn, "magnitude": wtl, "source": None},
    "Wind Direction at 100m (WD_{100})": {
        "scope": atm,
        "magnitude": drc,
        "source": None,
    },
    "Wind Direction at 10m (WD_{10})": {"scope": atm, "magnitude": drc, "source": None},
    "Wind Speed at 100m (WS_{100})": {"scope": atm, "magnitude": spd, "source": None},
    "Wind Speed at 10m (WS_{10})": {"scope": atm, "magnitude": spd, "source": None},
    "Wind Speed at 10m - Adjusted for wave model forcing (WS_{10})": {
        "scope": atm,
        "magnitude": spd,
        "source": None,
    },
    "Zero-crossing Wave Period (T_{02})": {
        "scope": wvs,
        "magnitude": prd,
        "source": swl,
    },
    "Zero-crossing Wave Period - Swell (T_{02,Swell})": {
        "scope": wvs,
        "magnitude": prd,
        "source": swl,
    },
    "Zero-crossing Wave Period - Wind-Sea (T_{02,Sea})": {
        "scope": wvs,
        "magnitude": prd,
        "source": wnd,
    },
}
