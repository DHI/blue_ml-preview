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


data_folder = "./blue_ml/tests/testdata/uk_waves/"

filenames = os.listdir(data_folder)
filenames = [fn for fn in filenames if fn[-3:] == ".nc"]
filename = filenames[0]

filepath = f"{data_folder}{filename}"

CONFIG.strict_source_seperator = False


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
    ts = Timeseries(ds, feature_names=feature_names, target_names=target_names)

    # Initialize Pipeline
    pipeline_steps = [
        ("minmax", MinMaxScaler()),
        ("cc", CrossCorrelatedFeatures()),
        ("lags", IncludeLaggedFeatures(items=["Peak Wave Period"])),
        ("dropna", DropNaN()),
    ]
    pipeline = BluePipeline(pipeline_steps)
    processed_ts = pipeline.fit_transform(ts)
    # Fit model
    xgb = BlueGBoost()
    xgb.fit(processed_ts)
    # Predict with model
    prediction = xgb.predict(use_test=True)
    print(prediction)

    end = datetime.now()
    elapsed = end - start
    print(elapsed.total_seconds())


if __name__ == "__main__":
    test_performance()
