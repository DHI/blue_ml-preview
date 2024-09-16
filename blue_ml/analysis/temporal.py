import pandas as pd
import numpy as np

from typing import Union

from statsmodels.tsa.stattools import ccf

from blue_ml.timeseries import Timeseries


def crosscorrelation(
    x: Union[np.array, pd.Series], y: Union[np.array, pd.Series], nlags: int = 30
):

    if isinstance(x, pd.Series):
        x = x.values

    if isinstance(y, pd.Series):
        y = y.values

    ccf_left = ccf(y, x, nlags=nlags)[::-1][:-1]
    ccf_right = ccf(x, y, nlags=nlags)
    ccf_values = np.concatenate([ccf_left, ccf_right])
    lag_axis = np.arange(-(nlags - 1), nlags)
    return pd.Series(ccf_values, index=lag_axis)


def get_crosscorr_dataframe(
    x: Timeseries, cc_threshold: float = 0.4, max_n_lags: int = 48
):

    features = x.features
    targets = x.targets

    assert len(targets.names) == 1, "Only works with 1-D targets"
    y = targets.values.ravel()

    ccf_results = []
    for col in features.names:
        ccf_as_series = crosscorrelation(
            x=features.to_dataframe()[col], y=y, nlags=max_n_lags
        )
        if ccf_as_series.abs().max() > cc_threshold:
            ccf_as_series.name = col
            ccf_results.append(ccf_as_series)

    return pd.concat(ccf_results, axis=1)
