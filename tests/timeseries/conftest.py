import numpy as np
import pandas as pd
import xarray as xr
from pytest import fixture
from blue_ml import Timeseries


@fixture
def features_as_array() -> np.ndarray:
    features = np.array(
        [
            [-1.49796895, -0.82252252, 0.56092472],
            [1.43611491, -0.2366756, -0.63404934],
            [-1.96286255, -0.72775796, 0.172994],
            [-0.56163911, 0.6383093, 2.09163152],
            [-1.12476972, -0.66458688, -1.082212],
            [1.4231579, -1.15483583, -1.57979504],
            [-0.50123553, 0.02911872, -0.43260534],
            [-2.91320962, -0.99827736, -1.64782989],
            [0.60246753, -0.13896486, 1.22451204],
            [0.3999399, 0.06955294, -0.67482889],
        ]
    )
    return features


@fixture
def targets_as_array() -> np.ndarray:
    targets = np.array(
        [
            [0.71877297],
            [0.75220723],
            [0.85155436],
            [0.64818946],
            [0.3050551],
            [0.43037373],
            [0.34241431],
            [0.4821469],
            [0.05352517],
            [0.20586265],
        ]
    )
    return targets


@fixture
def features_with_nans(features_as_array) -> np.ndarray:
    features_with_zeros_and_nans = np.where(features_as_array > 0.9, np.nan, features_as_array)
    features_with_zeros_and_nans = np.where(features_as_array < -0.98, 0, features_with_zeros_and_nans)
    return features_with_zeros_and_nans


@fixture
def features_and_targets_as_array(features_as_array, targets_as_array) -> np.ndarray:
    return np.concatenate([features_as_array, targets_as_array], axis=1)


@fixture
def time_index():
    reference_time = pd.date_range(start="1/1/2018", periods=10, freq="D")
    return reference_time


@fixture
def simple_feature_names():
    return ["a", "b", "c"]


@fixture
def simple_target_names():
    return ["z"]


@fixture
def features_as_df(features_as_array, time_index, simple_feature_names):
    return pd.DataFrame(features_as_array, index=time_index, columns=simple_feature_names)


@fixture
def features_with_nans_as_df(features_with_nans, time_index, simple_feature_names):
    return pd.DataFrame(features_with_nans, index=time_index, columns=simple_feature_names)


@fixture
def targets_as_df(targets_as_array, time_index, simple_target_names):
    return pd.DataFrame(targets_as_array, index=time_index, columns=simple_target_names)


@fixture
def features_as_dataarray(features_as_array, simple_feature_names):
    return xr.DataArray(
        features_as_array,
        coords={"time": time_index, "variable": simple_feature_names},
        dims=["time", "variable"],
        attrs={"_vartype": "feature"},
    )


@fixture
def target_as_dataarray(targets_as_array, simple_target_names):
    return xr.DataArray(
        targets_as_array,
        coords={"time": time_index, "variable": simple_target_names},
        dims=["time", "variable"],
        attrs={"_vartype": "target"},
    )


@fixture
def simple_timeseries(features_as_df, targets_as_df):
    return Timeseries(features=features_as_df, targets=targets_as_df, attrs={"a": {"k_test": "v_test"}})


@fixture
def simple_timeseries_with_nans(features_with_nans_as_df, targets_as_df):
    return Timeseries(features=features_with_nans_as_df, targets=targets_as_df, attrs={"a": {"k_test": "v_test"}})


@fixture
def arbitrary_vector():
    return np.array(
        [
            -1.57290286,
            -0.09043694,
            -0.22696088,
            -0.4522445,
            1.29572202,
            -1.53621211,
            0.29674169,
            0.47551846,
            0.78910367,
            -2.60634748,
        ]
    )


@fixture
def arbitrary_series(arbitrary_vector, time_index):
    return pd.Series(arbitrary_vector, index=time_index)
