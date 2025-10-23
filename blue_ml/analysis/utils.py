from typing import Tuple, Union

import numpy as np
import pandas as pd
import statsmodels.api as sm  # type: ignore[import-untyped]
from sklearn.metrics import mean_squared_error  # type: ignore[import-untyped]
from statsmodels.tsa.stattools import ccf  # type: ignore[import-untyped]

from blue_ml.timeseries import Timeseries


def fit_smooth_curve(
    h: float,
    x_vals: np.ndarray,
    y_vals: np.ndarray,
    *,
    is_opt: bool = True,
    n: int = 100,
) -> Union[float, Tuple[np.ndarray, np.ndarray]]:
    if is_opt:
        qs = np.quantile(x_vals, q=(0.005, 0.995))
        idx_qs = np.where((x_vals > qs[0]) * (x_vals < qs[1]))
        y_loess = sm.nonparametric.lowess(
            y_vals[idx_qs], x_vals[idx_qs], frac=h, xvals=x_vals
        )
        return mean_squared_error(y_vals, y_loess)
    else:
        x_loess = np.linspace(x_vals.min(), x_vals.max(), n)
        y_loess = sm.nonparametric.lowess(y_vals, x_vals, frac=h, xvals=x_loess)
        return x_loess, y_loess


def crosscorrelation(
    x: Union[np.ndarray, pd.Series], y: Union[np.ndarray, pd.Series], nlags: int = 30
):
    if isinstance(x, pd.Series):
        x = np.asarray(x.values)

    if isinstance(y, pd.Series):
        y = np.asarray(y.values)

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
