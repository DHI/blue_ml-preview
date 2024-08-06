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
    CurrentSpeed = 5
    WaterLevel = 6
    AirPressure = 7
    DirectionalStdDev = 8


class WaveSource(Enum):
    WindSea = 1
    Swell = 2
    Combined = 3


class WaveFeature(Enum):
    Mean = 1
    Peak = 2
    ZeroCrossing = 3


wvs = ModelScope.Waves
atm = ModelScope.Atmosphere
ocn = ModelScope.Ocean

swh = Magnitude.SignWaveHeight
wvd = Magnitude.WaveDirection
wvp = Magnitude.WavePeriod
wds = Magnitude.WindSpeed
crs = Magnitude.CurrentSpeed
wtl = Magnitude.WaterLevel
arp = Magnitude.AirPressure
dsd = Magnitude.DirectionalStdDev

wnd = WaveSource.WindSea
swl = WaveSource.Swell
cmb = WaveSource.Combined

mea = WaveFeature.Mean
pea = WaveFeature.Peak
zec = WaveFeature.ZeroCrossing

variable_dict = {
    "Air Pressure at Mean Sea Level (P_{Air})": {
        "scope": atm,
        "magnitude": arp,
        "source": None,
        "feature": None,
    },
    "Current Direction (CD)": {
        "scope": ocn,
        "magnitude": wvd,
        "source": None,
        "feature": None,
    },
    "Current Speed (CS)": {
        "scope": ocn,
        "magnitude": crs,
        "source": None,
        "feature": None,
    },
    "Directional Standard Deviation (DSD)": {
        "scope": wvs,
        "magnitude": dsd,
        "source": cmb,
        "feature": None,
    },
    "Directional Standard Deviation - Swell (DSD_{Swell})": {
        "scope": wvs,
        "magnitude": dsd,
        "source": swl,
        "feature": None,
    },
    "Directional Standard Deviation - Wind-Sea (DSD_{Sea})": {
        "scope": wvs,
        "magnitude": dsd,
        "source": wnd,
        "feature": None,
    },
    "Mean Wave Direction (MWD)": {
        "scope": wvs,
        "magnitude": wvd,
        "source": cmb,
        "feature": mea,
    },
    "Mean Wave Direction - Swell (MWD_{Swell})": {
        "scope": wvs,
        "magnitude": wvd,
        "source": swl,
        "feature": mea,
    },
    "Mean Wave Direction - Wind-Sea (MWD_{Sea})": {
        "scope": wvs,
        "magnitude": wvd,
        "source": wnd,
        "feature": mea,
    },
    "Mean Wave Period (T_{01})": {
        "scope": wvs,
        "magnitude": wvp,
        "source": cmb,
        "feature": mea,
    },
    "Mean Wave Period - Swell (T_{01,Swell})": {
        "scope": wvs,
        "magnitude": wvp,
        "source": swl,
        "feature": mea,
    },
    "Mean Wave Period - Wind-Sea (T_{01,Sea})": {
        "scope": wvs,
        "magnitude": wvp,
        "source": wnd,
        "feature": mea,
    },
    "Peak Wave Direction (PWD)": {
        "scope": wvs,
        "magnitude": wvd,
        "source": cmb,
        "feature": pea,
    },
    "Peak Wave Direction - Swell (PWD_{Swell})": {
        "scope": wvs,
        "magnitude": wvd,
        "source": swl,
        "feature": pea,
    },
    "Peak Wave Direction - Wind-Sea (PWD_{Sea})": {
        "scope": wvs,
        "magnitude": wvd,
        "source": wnd,
        "feature": pea,
    },
    "Peak Wave Period (T_{p})": {
        "scope": wvs,
        "magnitude": wvp,
        "source": cmb,
        "feature": pea,
    },
    "Peak Wave Period - Swell (T_{p,Swell})": {
        "scope": wvs,
        "magnitude": wvp,
        "source": swl,
        "feature": pea,
    },
    "Peak Wave Period - Wind-Sea (T_{p,Sea})": {
        "scope": wvs,
        "magnitude": wvp,
        "source": wnd,
        "feature": pea,
    },
    "Sign. Wave Height (H_{m0})": {
        "scope": wvs,
        "magnitude": swh,
        "source": cmb,
        "feature": None,
    },
    "Sign. Wave Height - Swell (H_{m0,Swell})": {
        "scope": wvs,
        "magnitude": swh,
        "source": swl,
        "feature": None,
    },
    "Sign. Wave Height - Wind-Sea (H_{m0,Sea})": {
        "scope": wvs,
        "magnitude": swh,
        "source": wnd,
        "feature": None,
    },
    "Water Level (WL)": {
        "scope": ocn,
        "magnitude": wtl,
        "source": None,
        "feature": None,
    },
    "Wind Direction at 100m (WD_{100})": {
        "scope": atm,
        "magnitude": wvd,
        "source": None,
        "feature": None,
    },
    "Wind Direction at 10m (WD_{10})": {
        "scope": atm,
        "magnitude": wvd,
        "source": None,
        "feature": None,
    },
    "Wind Speed at 100m (WS_{100})": {
        "scope": atm,
        "magnitude": wds,
        "source": None,
        "feature": None,
    },
    "Wind Speed at 10m (WS_{10})": {
        "scope": atm,
        "magnitude": wds,
        "source": None,
        "feature": None,
    },
    "Wind Speed at 10m - Adjusted for wave model forcing (WS_{10})": {
        "scope": atm,
        "magnitude": wds,
        "source": None,
        "feature": None,
    },
    "Zero-crossing Wave Period (T_{02})": {
        "scope": wvs,
        "magnitude": wvp,
        "source": swl,
        "feature": zec,
    },
    "Zero-crossing Wave Period - Swell (T_{02,Swell})": {
        "scope": wvs,
        "magnitude": wvp,
        "source": swl,
        "feature": zec,
    },
    "Zero-crossing Wave Period - Wind-Sea (T_{02,Sea})": {
        "scope": wvs,
        "magnitude": wvp,
        "source": wnd,
        "feature": zec,
    },
}
