"""Tests for Timeseries instances with empty targets.

These tests verify that Timeseries operations handle empty targets correctly,
particularly when functions like dropna() are called, which might incorrectly
drop all timesteps when targets are empty.
"""

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from blue_ml import Timeseries
from blue_ml.timeseries.factories import TimeseriesFactory
from blue_ml.timeseries.transforms import DropNaN, FillMissing


@pytest.fixture
def features_df():
    """Create a DataFrame with features and no NaN values."""
    time_index = pd.date_range(start="2020-01-01", periods=10, freq="D")
    return pd.DataFrame(
        {
            "a": np.random.randn(10),
            "b": np.random.randn(10),
            "c": np.random.randn(10),
        },
        index=time_index,
    )


@pytest.fixture
def features_df_with_nans():
    """Create a DataFrame with features containing some NaN values."""
    time_index = pd.date_range(start="2020-01-01", periods=10, freq="D")
    data = {
        "a": np.random.randn(10),
        "b": np.random.randn(10),
        "c": np.random.randn(10),
    }
    df = pd.DataFrame(data, index=time_index)
    # Add some NaN values to features
    df.loc[df.index[2], "a"] = np.nan
    df.loc[df.index[5], "b"] = np.nan
    return df


@pytest.fixture
def timeseries_with_empty_targets(features_df):
    """Create a Timeseries with empty targets using TimeseriesFactory."""
    return TimeseriesFactory.for_prediction(features=features_df)


@pytest.fixture
def timeseries_with_empty_targets_and_nans(features_df_with_nans):
    """Create a Timeseries with empty targets and NaN values in features."""
    return TimeseriesFactory.for_prediction(features=features_df_with_nans)


class TestTimeseriesWithEmptyTargets:
    """Tests for basic operations on Timeseries with empty targets."""

    def test_create_timeseries_with_empty_targets(self, timeseries_with_empty_targets):
        """Test that a Timeseries with empty targets can be created."""
        ts = timeseries_with_empty_targets
        assert ts is not None
        assert ts.has_targets is False
        assert len(ts.targets.names) == 0
        assert ts.n_features == 3
        assert ts.n_time == 10

    def test_as_xarray_with_empty_targets(self, timeseries_with_empty_targets):
        """Test that as_xarray() works correctly with empty targets."""
        ts = timeseries_with_empty_targets
        ds = ts.as_xarray()
        
        # Should only contain features, no targets
        assert len(ds.data_vars) == 3
        assert set(ds.data_vars) == {"a", "b", "c"}
        assert "time" in ds.coords
        assert len(ds.time) == 10


class TestDropNaWithEmptyTargets:
    """Tests for dropna operations on Timeseries with empty targets."""

    def test_dropna_preserves_all_timesteps_when_no_nans(
        self, timeseries_with_empty_targets
    ):
        """Test that dropna() preserves all timesteps when features have no NaNs.
        
        This is a regression test for the issue where empty targets caused
        dropna() to drop all timesteps.
        """
        ts = timeseries_with_empty_targets
        original_n_time = ts.n_time
        
        ts_dropped = ts.dropna()
        
        assert ts_dropped.n_time == original_n_time
        assert ts_dropped.has_targets is False

    def test_dropna_only_drops_nan_rows_in_features(
        self, timeseries_with_empty_targets_and_nans
    ):
        """Test that dropna() only drops rows with NaN values in features.
        
        With empty targets, dropna() should only consider feature values,
        not incorrectly treat empty targets as all-NaN.
        """
        ts = timeseries_with_empty_targets_and_nans
        original_n_time = ts.n_time
        
        ts_dropped = ts.dropna()
        
        # We added NaN at indices 2 and 5, so we should have 8 timesteps
        assert ts_dropped.n_time == original_n_time - 2
        assert ts_dropped.has_targets is False
        # Verify no NaN values remain
        assert not np.any(np.isnan(ts_dropped.features.to_dataframe().values))

    def test_dropna_does_not_drop_all_timesteps_with_empty_targets(
        self, timeseries_with_empty_targets
    ):
        """Explicit test that dropna() does not drop all timesteps due to empty targets."""
        ts = timeseries_with_empty_targets
        
        ts_dropped = ts.dropna()
        
        # This should not result in an empty timeseries
        assert ts_dropped.n_time > 0
        assert ts_dropped.n_time == ts.n_time


class TestDropNaNTransformWithEmptyTargets:
    """Tests for DropNaN transform on Timeseries with empty targets."""

    def test_dropnan_transform_preserves_timesteps(
        self, timeseries_with_empty_targets
    ):
        """Test that DropNaN transform preserves timesteps when no NaNs exist."""
        ts = timeseries_with_empty_targets
        transform = DropNaN()
        
        ts_transformed = transform.fit_transform(ts)
        
        assert ts_transformed.n_time == ts.n_time
        assert ts_transformed.has_targets is False

    def test_dropnan_transform_only_drops_nan_rows(
        self, timeseries_with_empty_targets_and_nans
    ):
        """Test that DropNaN transform only drops rows with NaN values."""
        ts = timeseries_with_empty_targets_and_nans
        transform = DropNaN()
        
        ts_transformed = transform.fit_transform(ts)
        
        # We added NaN at indices 2 and 5, so we should have 8 timesteps
        assert ts_transformed.n_time == ts.n_time - 2
        assert ts_transformed.has_targets is False


class TestFillMissingWithEmptyTargets:
    """Tests for fill_missing_values on Timeseries with empty targets."""

    def test_fill_missing_values_with_empty_targets(
        self, timeseries_with_empty_targets_and_nans
    ):
        """Test that fill_missing_values works with empty targets."""
        ts = timeseries_with_empty_targets_and_nans
        
        ts_filled = ts.fill_missing_values()
        
        assert ts_filled.n_time == ts.n_time
        assert ts_filled.has_targets is False
        # Verify no NaN values remain in features
        assert not np.any(np.isnan(ts_filled.features.to_dataframe().values))


class TestCopyWithEmptyTargets:
    """Tests for copy operations on Timeseries with empty targets."""

    def test_copy_preserves_empty_targets(self, timeseries_with_empty_targets):
        """Test that copying a Timeseries preserves empty targets state."""
        ts = timeseries_with_empty_targets
        
        ts_copy = ts.copy()
        
        assert ts_copy.has_targets is False
        assert ts_copy.n_time == ts.n_time
        assert ts_copy.n_features == ts.n_features


class TestSlicingWithEmptyTargets:
    """Tests for slicing operations on Timeseries with empty targets."""

    def test_time_slice_preserves_empty_targets(self, timeseries_with_empty_targets):
        """Test that time slicing preserves empty targets state."""
        ts = timeseries_with_empty_targets
        
        # Select a subset of time
        ts_sliced = ts.sel(time=slice(ts.time[2], ts.time[7]))
        
        assert ts_sliced.has_targets is False
        assert ts_sliced.n_time == 6  # indices 2 to 7 inclusive


class TestEmptyTargetsEdgeCases:
    """Edge case tests for Timeseries with empty targets."""

    def test_dropna_with_all_nan_feature_and_empty_targets(self):
        """Test dropna when a feature column is all NaN and targets are empty."""
        time_index = pd.date_range(start="2020-01-01", periods=5, freq="D")
        features_df = pd.DataFrame(
            {
                "a": [1.0, 2.0, 3.0, 4.0, 5.0],
                "b": [np.nan, np.nan, np.nan, np.nan, np.nan],  # All NaN
            },
            index=time_index,
        )
        ts = TimeseriesFactory.for_prediction(features=features_df)
        
        ts_dropped = ts.dropna(how="any")
        
        # All rows have NaN in column 'b', so all should be dropped
        assert ts_dropped.n_time == 0

    def test_dropna_how_all_with_empty_targets(self):
        """Test dropna with how='all' on Timeseries with empty targets."""
        time_index = pd.date_range(start="2020-01-01", periods=5, freq="D")
        features_df = pd.DataFrame(
            {
                "a": [1.0, np.nan, 3.0, np.nan, 5.0],
                "b": [np.nan, np.nan, np.nan, np.nan, np.nan],  # All NaN
            },
            index=time_index,
        )
        ts = TimeseriesFactory.for_prediction(features=features_df)
        
        ts_dropped = ts.dropna(how="all")
        
        # Only row at index 1 has all NaN values (a=NaN, b=NaN)
        # Row at index 3 also has all NaN values
        # Actually, checking more carefully: row 0: a=1, b=NaN (not all NaN)
        # row 1: a=NaN, b=NaN (all NaN) - should be dropped
        # row 2: a=3, b=NaN (not all NaN)
        # row 3: a=NaN, b=NaN (all NaN) - should be dropped
        # row 4: a=5, b=NaN (not all NaN)
        assert ts_dropped.n_time == 3  # Rows 0, 2, 4 should remain

    def test_empty_timeseries_after_dropna_operations(self, features_df):
        """Test handling of completely empty timeseries after dropna."""
        # Create features with all NaN values
        time_index = features_df.index
        all_nan_features = pd.DataFrame(
            {
                "a": [np.nan] * len(time_index),
                "b": [np.nan] * len(time_index),
            },
            index=time_index,
        )
        ts = TimeseriesFactory.for_prediction(features=all_nan_features)
        
        ts_dropped = ts.dropna()
        
        # All rows should be dropped
        assert ts_dropped.n_time == 0
        assert ts_dropped.has_targets is False


class TestTargetsWithNaNValues:
    """Tests for Timeseries with targets that have NaN values (not empty)."""

    def test_dropna_with_nan_targets_drops_correct_rows(self):
        """Test that dropna correctly handles targets with NaN values."""
        time_index = pd.date_range(start="2020-01-01", periods=5, freq="D")
        features_df = pd.DataFrame(
            {
                "a": [1.0, 2.0, 3.0, 4.0, 5.0],
                "b": [1.0, 2.0, 3.0, 4.0, 5.0],
            },
            index=time_index,
        )
        targets_df = pd.DataFrame(
            {
                "z": [1.0, np.nan, 3.0, np.nan, 5.0],  # NaN at indices 1 and 3
            },
            index=time_index,
        )
        ts = Timeseries(features=features_df, targets=targets_df)
        
        ts_dropped = ts.dropna()
        
        # Rows with NaN in targets should be dropped
        assert ts_dropped.n_time == 3
        assert ts_dropped.has_targets is True

    def test_contrast_empty_vs_nan_targets(self, features_df):
        """Compare behavior between empty targets and NaN-filled targets."""
        # Case 1: Empty targets (no target variables)
        ts_empty_targets = TimeseriesFactory.for_prediction(features=features_df)
        
        # Case 2: Targets with all NaN values (has target variables but values are NaN)
        targets_all_nan = pd.DataFrame(
            {"z": [np.nan] * len(features_df)},
            index=features_df.index,
        )
        ts_nan_targets = Timeseries(features=features_df, targets=targets_all_nan)
        
        # Apply dropna to both
        ts_empty_dropped = ts_empty_targets.dropna()
        ts_nan_dropped = ts_nan_targets.dropna()
        
        # Empty targets case: should preserve all timesteps (no NaN to drop)
        assert ts_empty_dropped.n_time == features_df.shape[0]
        
        # NaN targets case: should drop all timesteps (all have NaN)
        assert ts_nan_dropped.n_time == 0
