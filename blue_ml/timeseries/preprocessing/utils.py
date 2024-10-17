import xarray as xr

from darts import TimeSeries as DartsTimeSeries
from darts.utils.missing_values import fill_missing_values

from blue_ml.timeseries import Timeseries
from blue_ml.config import CONFIG


def fill_gaps_with_darts(ts: Timeseries, freq: str) -> Timeseries:

    def fill_gaps_of_view(tsview: Timeseries) -> xr.Dataset:
        datavars = tsview.names
        attributes = {var: tsview._ds[var].attrs for var in datavars}

        dts = DartsTimeSeries.from_dataframe(tsview.to_dataframe(), fill_missing_dates=True, freq=freq)
        dts = fill_missing_values(dts)

        ds = xr.Dataset.from_dataframe(dts.pd_dataframe())
        for var in datavars:
            ds[var].attrs = attributes[var]

        return ds

    filled_features = fill_gaps_of_view(ts.features)
    filled_targets = fill_gaps_of_view(ts.targets)

    return Timeseries(targets=filled_targets, features=filled_features)
