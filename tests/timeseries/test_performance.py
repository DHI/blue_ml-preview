import os

import cProfile
import pstats

import pytest

# Removes warning on openDNN
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import xarray as xr
from blue_ml.timeseries import Timeseries
from blue_ml.timeseries.transforms import (
    MinMaxScaler,
    CrossCorrelatedFeatures,
    IncludeLaggedFeatures,
    DropNaN,
    AppliedFunction,
)

from blue_ml.timeseries.pipeline import BluePipeline
from blue_ml.machinelearning.architectures import BlueGBoost
from blue_ml.config import CONFIG


data_folder = (
    os.path.join(os.path.dirname(__file__), "..", "testdata", "uk_waves") + os.sep
)

filenames = os.listdir(data_folder)
filenames = [fn for fn in filenames if fn[-3:] == ".nc"]
filename = filenames[0]

filepath = f"{data_folder}{filename}"

CONFIG.strict_source_separator = False


@pytest.mark.skip(reason="Performance test, not a unit test. Relies on external data.")
def test_access_names():
    ds = xr.open_dataset(filepath)
    target_names = ["Sign. Wave Height"]
    feature_names = list(set(ds.data_vars).difference(set(target_names)))
    # Initialize time series:
    #  - Declaring features by attribute
    ts = Timeseries(ds, features=feature_names, targets=target_names)

    for _ in range(500):
        ts.names


@pytest.mark.skip(reason="Performance test, not a unit test. Relies on external data.")
def test_performance():
    ds = xr.open_dataset(filepath)
    target_names = ["Sign. Wave Height"]
    feature_names = list(set(ds.data_vars).difference(set(target_names)))
    features_to_keep = feature_names[:10]
    features_to_drop = feature_names[10:]

    # Initialize time series:
    #  - Declaring features by attribute
    ts = Timeseries(ds, features=feature_names, targets=target_names)
    ts.drop(features_to_drop, inplace=True)

    # Initialize Pipeline
    pipeline_steps = [
        (
            "lags",
            IncludeLaggedFeatures(items=features_to_keep, lags=[-10, -5, -4, 3, 10]),
        ),
        ("dropna", DropNaN()),
        ("squared", AppliedFunction(func=lambda x: x**2)),
        ("minmax", MinMaxScaler()),
        ("cc", CrossCorrelatedFeatures()),
    ]
    pipeline = BluePipeline(pipeline_steps)
    processed_ts = pipeline.fit_transform(ts)
    # Fit model
    xgb = BlueGBoost(gb_params=dict(n_estimators=7))
    xgb.fit(processed_ts)
    # Predict with model
    _ = xgb.predict(use_test=True)


def main():
    with cProfile.Profile() as pr:
        test_access_names()

    stats = pstats.Stats(pr)
    stats.sort_stats(pstats.SortKey.TIME)
    # stats.print_stats()
    stats.dump_stats(filename="profile.prof")


if __name__ == "__main__":
    main()
    print("Done!")
