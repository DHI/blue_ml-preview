"""Tests for TimeseriesFactory."""

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from blue_ml.timeseries.factories import TimeseriesFactory
from blue_ml.timeseries.timeseries_data import TimeseriesData
from blue_ml.timeseries.timeseries_item import ItemClass


class TestTimeseriesFactoryForTraining:
    """Tests for TimeseriesFactory.for_training() method."""

    def test_for_training_with_dataframes(self, simple_df, single_column_df):
        """Test for_training with pandas DataFrames."""
        ts = TimeseriesFactory.for_training(
            features=simple_df,
            targets=single_column_df,
        )
        assert ts.has_targets is True
        assert set(ts.features.names) == {"a", "b", "c"}
        assert set(ts.targets.names) == {"z"}
        assert ts.n_time == 10

    def test_for_training_with_xarray_datasets(self, dataset_10x3, dataset_10x1):
        """Test for_training with xarray Datasets."""
        ts = TimeseriesFactory.for_training(
            features=dataset_10x3,
            targets=dataset_10x1,
        )
        assert ts.has_targets is True
        assert set(ts.features.names) == {"a", "b", "c"}
        assert set(ts.targets.names) == {"z"}

    def test_for_training_with_mikeio_dataset(self, simple_df, single_column_df):
        """Test for_training with mikeio.Dataset for features."""
        import mikeio

        # Create a mikeio.Dataset from numpy arrays with time index
        time = simple_df.index
        data_a = simple_df["a"].values
        data_b = simple_df["b"].values
        data_c = simple_df["c"].values

        mio_features = mikeio.Dataset.from_numpy(
            data=[data_a, data_b, data_c],
            time=time,
            items=[
                mikeio.ItemInfo("a"),
                mikeio.ItemInfo("b"),
                mikeio.ItemInfo("c"),
            ],
        )

        ts = TimeseriesFactory.for_training(
            features=mio_features,
            targets=single_column_df,
        )
        assert ts.has_targets is True
        assert set(ts.features.names) == {"a", "b", "c"}
        assert set(ts.targets.names) == {"z"}
        assert ts.n_time == 10
        assert np.allclose(ts["a"].values, data_a)

    def test_for_training_with_mikeio_dataset_both(self, simple_df, single_column_df):
        """Test for_training with mikeio.Dataset for both features and targets."""
        import mikeio

        time = simple_df.index

        mio_features = mikeio.Dataset.from_numpy(
            data=[simple_df["a"].values, simple_df["b"].values, simple_df["c"].values],
            time=time,
            items=[
                mikeio.ItemInfo("a"),
                mikeio.ItemInfo("b"),
                mikeio.ItemInfo("c"),
            ],
        )

        mio_targets = mikeio.Dataset.from_numpy(
            data=[single_column_df["z"].values],
            time=time,
            items=[mikeio.ItemInfo("z")],
        )

        ts = TimeseriesFactory.for_training(
            features=mio_features,
            targets=mio_targets,
        )
        assert ts.has_targets is True
        assert set(ts.features.names) == {"a", "b", "c"}
        assert set(ts.targets.names) == {"z"}
        assert ts.n_time == 10

    def test_for_training_with_mikeio_dataarray(self, simple_df, single_column_df):
        """Test for_training with mikeio.DataArray."""
        import mikeio

        time = simple_df.index

        # Create mikeio.DataArray for features (single item)
        mio_feature = mikeio.DataArray(
            data=simple_df["a"].values,
            time=time,
            item=mikeio.ItemInfo("a"),
        )

        # Create mikeio.DataArray for target
        mio_target = mikeio.DataArray(
            data=single_column_df["z"].values,
            time=time,
            item=mikeio.ItemInfo("z"),
        )

        ts = TimeseriesFactory.for_training(
            features=mio_feature,
            targets=mio_target,
        )
        assert ts.has_targets is True
        assert set(ts.features.names) == {"a"}
        assert set(ts.targets.names) == {"z"}
        assert ts.n_time == 10

    def test_for_training_with_item_attrs(self, simple_df, single_column_df):
        """Test for_training with item attributes."""
        ts = TimeseriesFactory.for_training(
            features=simple_df,
            targets=single_column_df,
            item_attrs={"a": {"unit": "m/s"}},
        )
        assert ts.has_targets is True
        assert ts["a"].attrs.get("unit") == "m/s"

    def test_for_training_with_timeseries_data(self, simple_df, single_column_df):
        """Test for_training with TimeseriesData objects."""
        features_data = TimeseriesData(simple_df, ItemClass.FEATURE)
        targets_data = TimeseriesData(single_column_df, ItemClass.TARGET)

        ts = TimeseriesFactory.for_training(
            features=features_data,
            targets=targets_data,
        )
        assert ts.has_targets is True
        assert set(ts.features.names) == {"a", "b", "c"}
        assert set(ts.targets.names) == {"z"}
        assert ts.n_time == 10

    def test_for_training_with_timeseries_data_mixed(self, simple_df, single_column_df):
        """Test for_training with TimeseriesData for features and DataFrame for targets."""
        features_data = TimeseriesData(simple_df, ItemClass.FEATURE)

        ts = TimeseriesFactory.for_training(
            features=features_data,
            targets=single_column_df,
        )
        assert ts.has_targets is True
        assert set(ts.features.names) == {"a", "b", "c"}
        assert set(ts.targets.names) == {"z"}
        assert ts.n_time == 10


class TestTimeseriesFactoryForPrediction:
    """Tests for TimeseriesFactory.for_prediction() method."""

    def test_for_prediction_with_dataframe(self, simple_df):
        """Test for_prediction with pandas DataFrame."""
        ts = TimeseriesFactory.for_prediction(features=simple_df)
        assert ts.has_targets is False
        assert set(ts.features.names) == {"a", "b", "c"}
        assert ts.n_time == 10

    def test_for_prediction_with_series(self, time_index):
        """Test for_prediction with pandas Series."""
        series = pd.Series(np.random.randn(10), index=time_index, name="feature")
        ts = TimeseriesFactory.for_prediction(features=series)
        assert ts.has_targets is False
        assert ts.n_time == 10

    def test_for_prediction_with_xarray_dataset(self, dataset_10x3):
        """Test for_prediction with xarray Dataset."""
        ts = TimeseriesFactory.for_prediction(features=dataset_10x3)
        assert ts.has_targets is False
        assert set(ts.features.names) == {"a", "b", "c"}

    def test_for_prediction_with_xarray_dataarray(self, time_index):
        """Test for_prediction with xarray DataArray."""
        da = xr.DataArray(
            np.random.randn(10),
            coords={"time": time_index},
            dims=["time"],
            name="feature",
        )
        ts = TimeseriesFactory.for_prediction(features=da)
        assert ts.has_targets is False

    def test_for_prediction_with_mikeio_dataset(self, simple_df):
        """Test for_prediction with mikeio.Dataset."""
        import mikeio

        time = simple_df.index
        data_a = simple_df["a"].values
        data_b = simple_df["b"].values
        data_c = simple_df["c"].values

        mio_features = mikeio.Dataset.from_numpy(
            data=[data_a, data_b, data_c],
            time=time,
            items=[
                mikeio.ItemInfo("a"),
                mikeio.ItemInfo("b"),
                mikeio.ItemInfo("c"),
            ],
        )

        ts = TimeseriesFactory.for_prediction(features=mio_features)
        assert ts.has_targets is False
        assert set(ts.features.names) == {"a", "b", "c"}
        assert ts.n_time == 10
        assert np.allclose(ts["a"].values, data_a)
        assert np.allclose(ts["b"].values, data_b)
        assert np.allclose(ts["c"].values, data_c)

    def test_for_prediction_with_mikeio_dataarray(self, simple_df):
        """Test for_prediction with mikeio.DataArray."""
        import mikeio

        time = simple_df.index
        data_a = simple_df["a"].values

        mio_feature = mikeio.DataArray(
            data=data_a,
            time=time,
            item=mikeio.ItemInfo("a"),
        )

        ts = TimeseriesFactory.for_prediction(features=mio_feature)
        assert ts.has_targets is False
        assert set(ts.features.names) == {"a"}
        assert ts.n_time == 10
        assert np.allclose(ts["a"].values, data_a)

    def test_for_prediction_with_item_attrs(self, simple_df):
        """Test for_prediction with item attributes."""
        ts = TimeseriesFactory.for_prediction(
            features=simple_df,
            item_attrs={"a": {"unit": "m/s"}},
        )
        assert ts.has_targets is False
        assert ts["a"].attrs.get("unit") == "m/s"

    def test_for_prediction_with_timeseries_data(self, simple_df):
        """Test for_prediction with TimeseriesData."""
        features_data = TimeseriesData(simple_df, ItemClass.FEATURE)

        ts = TimeseriesFactory.for_prediction(features=features_data)
        assert ts.has_targets is False
        assert set(ts.features.names) == {"a", "b", "c"}
        assert ts.n_time == 10

    def test_for_prediction_unsupported_type(self):
        """Test for_prediction raises TypeError for unsupported types."""
        with pytest.raises(TypeError, match="Unsupported features type"):
            TimeseriesFactory.for_prediction(features=[1, 2, 3])  # type: ignore
