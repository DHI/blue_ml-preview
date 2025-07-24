import pytest
import os

# Removes warning on openDNN
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import xarray as xr
from datetime import datetime
from blue_ml.timeseries import Timeseries
from blue_ml.timeseries.transforms import (
    MinMaxScaler,
    CrossCorrelatedFeatures,
    IncludeLaggedFeatures,
    DropNaN,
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

CONFIG.strict_source_seperator = False


@pytest.mark.skip("Only meant to run locally, since data is not available in CI.")
def test_performance():
    ds = xr.open_dataset(filepath)
    target_names = ["Sign. Wave Height"]
    feature_names = [
        "Peak Wave Period",
        "Mean Wave Period",
        "Zero-crossing Wave Period",
    ]
    start = datetime.now()
    # Initialize time series:
    #  - Declaring features by attribute
    ts = Timeseries(features=ds[feature_names], targets=ds[target_names])

    # Initialize Pipeline
    pipeline_steps = [
        ("minmax", MinMaxScaler()),
        ("cc", CrossCorrelatedFeatures()),
        ("lags", IncludeLaggedFeatures(items=["Peak Wave Period"])),
        ("dropna", DropNaN()),
    ]
    pipeline = BluePipeline(pipeline_steps)
    processed_ts = pipeline.fit_transform(ts)
    train_ts, test_ts = processed_ts.split(locations=[0.75])
    # Fit model
    xgb = BlueGBoost()
    xgb.fit(train_ts)
    # Predict with model
    prediction = xgb.predict(test_ts)
    print(prediction)

    end = datetime.now()
    elapsed = end - start
    print(elapsed.total_seconds())


if __name__ == "__main__":
    test_performance()
