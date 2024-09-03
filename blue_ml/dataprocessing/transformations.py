import numpy as np
import pandas as pd

import matplotlib.pyplot as plt

from typing import Tuple, List, Callable

from itertools import product
from scipy.fft import fft, fftfreq
from scipy.signal import find_peaks

from blue_ml.dataprocessing.utils import select_variable_names
from blue_ml.dataprocessing.categories import Magnitude, WindHeight, WaveSource


def transformation_pipeline(
    data: pd.DataFrame, functions: List[Callable]
) -> pd.DataFrame:

    f = functions[0]
    new_data, replaced_columns = f(data)
    for f in functions[1:]:
        new_data, repcol = f(new_data)
        replaced_columns.extend(repcol)
    replaced_columns = set(replaced_columns)

    return new_data.drop(columns=replaced_columns)


def replace_zeros_with_offset(
    data: pd.DataFrame, offset: float = 1e-8
) -> Tuple[pd.DataFrame, list]:

    wave_height_variables = select_variable_names(
        magnitude=[
            Magnitude.SignWaveHeight,
        ]
    )

    for varname in wave_height_variables:
        data.loc[data[varname] == 0, varname] = offset
    replaced_variables = []

    return data, replaced_variables


def transform_wave_height_to_log(data: pd.DataFrame) -> Tuple[pd.DataFrame, list]:

    wave_height_variables = select_variable_names(
        magnitude=[
            Magnitude.SignWaveHeight,
        ]
    )

    replaced_variables = []
    for varname in wave_height_variables:
        if varname in data.columns:
            newvar = f"log - {varname}"
            data[newvar] = data[varname].map(np.log)
            replaced_variables.append(varname)

    return data, replaced_variables


def transform_all_directions_to_harmonics(
    data: pd.DataFrame,
) -> Tuple[pd.DataFrame, list]:

    def transform_to_sin(x):
        return np.sin(2 * np.pi * (x / 360))

    def transform_to_cos(x):
        return np.cos(2 * np.pi * (x / 360))

    data = data.copy()

    direction_variables = select_variable_names(
        magnitude=[
            Magnitude.WindDirection,
            Magnitude.WaveDirection,
            Magnitude.CurrentDirection,
        ]
    )

    replaced_variables = []
    for dcn in direction_variables:
        if dcn in data.columns:
            sin_dcn, cos_dcn = f"sin - {dcn}", f"cos - {dcn}"
            data[sin_dcn] = data[dcn].apply(transform_to_sin)
            data[cos_dcn] = data[dcn].apply(transform_to_cos)

            replaced_variables.append(dcn)

    return data, replaced_variables


def decompose_wind_speed_into_cartesian_coords(
    data: pd.DataFrame,
) -> Tuple[pd.DataFrame, list]:

    # IMPORTANT: notice that we need to have transformed the directions to harmonics first
    data = data.copy()

    wind_speed_variables = select_variable_names(
        magnitude=Magnitude.WindSpeed, height=WindHeight.Ten
    )
    wind_direction_variables = select_variable_names(
        magnitude=Magnitude.WindDirection, height=WindHeight.Ten
    )

    replaced_variables = []
    for spd, dcn in product(wind_speed_variables, wind_direction_variables):
        sin_dcn, cos_dcn = f"sin - {dcn}", f"cos - {dcn}"
        if spd in data.columns:
            u, v = f"{spd} - u", f"{spd} - v"
            data[u] = data[sin_dcn] * data[spd]
            data[v] = data[cos_dcn] * data[spd]
            replaced_variables.append(spd)

    return data, replaced_variables


def include_fft_harmonics_of_current_speed(
    data: pd.DataFrame, plot_results: bool = False
) -> Tuple[pd.DataFrame, list]:

    data = data.copy()

    current_speed_variables = select_variable_names(magnitude=Magnitude.CurrentSpeed)
    assert (
        len(current_speed_variables) == 1
    ), "More than one current speed variable found"
    current_speed = data[current_speed_variables].values.flatten()

    n = len(current_speed)
    period = 3600  # in seconds

    yf = fft(current_speed)[0 : n // 2]
    xf = fftfreq(n, period)[: n // 2]
    yf_n = 2.0 / n * np.abs(yf)

    # TODO: the parameters of find_peaks were included ad-hoc with trial and error.
    # we might need a better version to ensure that we capture the peaks
    peak_indexes, peak_details = find_peaks(yf_n, prominence=0.01, distance=200)

    if plot_results:
        component_periods_in_hours = [(1 / x) / 3600 for x in xf[peak_indexes]]
        print([round(t, 1) for t in component_periods_in_hours])
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        axes[0].plot(current_speed[1:100], "-o")
        axes[1].plot(xf[1:], yf_n[1:])
        axes[1].scatter(xf[peak_indexes], yf_n[peak_indexes])

        axes[0].set_xlabel("Time")
        axes[0].set_ylabel("Current speed")
        axes[1].set_xlabel("Frequencies")
        axes[1].set_ylabel("FFT")

        plt.show()

    cs = current_speed_variables[0]
    replace_variables = current_speed_variables

    t = np.arange(0, data.shape[0], 1)  # hours
    for i in peak_indexes:
        freq_i = xf[i]
        amp_i = np.abs(yf[i])
        t_i = (1 / freq_i) / period  # period in hours
        data[f"sin_({int(t_i)}) - {cs}"] = amp_i * np.sin(
            (freq_i * period) * 2 * np.pi * t
        )
        data[f"cos_({int(t_i)}) - {cs}"] = amp_i * np.cos(
            (freq_i * period) * 2 * np.pi * t
        )

    return data, replace_variables


def weigh_wave_direction(data) -> Tuple[pd.DataFrame, list]:

    def w(x):
        """Weight function for DSD. When DSD = 90 deg, w = 0.05"""
        xi = 0.033285
        return np.exp(-xi * x)

    data = data.copy()

    replaced_variables = []
    for source in [WaveSource.Combined, WaveSource.WindSea, WaveSource.Swell]:
        wave_direction_variables = select_variable_names(
            magnitude=Magnitude.WaveDirection, source=source
        )
        dsd_variables = select_variable_names(
            magnitude=Magnitude.DirectionalStdDev, source=source
        )
        for wvd, dsd in product(wave_direction_variables, dsd_variables):
            data[f"{wvd} - weighted"] = w(data[dsd]) * data[wvd]
            replaced_variables.append(wvd)

    return data, replaced_variables
