import os

# Removes warning on openDNN
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import xarray as xr
from datetime import datetime
from blue_ml.timeseries import Timeseries


data_folder = "./blue_ml/tests/testdata/uk_waves/"

filenames = os.listdir(data_folder)
filenames = [fn for fn in filenames if fn[-3:] == ".nc"]
filename = filenames[0]

filepath = f"{data_folder}{filename}"


def test_performance():
    ds = xr.open_dataset(filepath)
    target_names = ["Sign. Wave Height"]
    feature_names = [
        "Peak Wave Period",
        "Mean Wave Period",
        "Zero-crossing Wave Period",
    ]
    start = datetime.now()
    ts = Timeseries(ds, feature_names=feature_names, target_names=target_names)
    print(ts.names)

    # Initialize time series:
    #  - Declaring features by attribute
    #  - Declaring targets by name
    #  - Declare time series split

    # Initialize Pipeline

    # Fit model
    end = datetime.now()
    elapsed = end - start
    print(elapsed.total_seconds())


# Candidates for migrating
# - drop
# - sel
# - isel

if __name__ == "__main__":
    test_performance()
