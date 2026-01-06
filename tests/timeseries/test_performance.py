"""
Performance tests for timeseries transforms.

These tests ensure that transforms operate within acceptable time bounds,
catching performance regressions like issue #73 (xr.merge called per item).

The tests use synthetic data to avoid external dependencies and set time
limits based on expected performance with batch operations.

Related issues:
- #73: Performance degradation in timeseries.transforms()
- #82: Performance fix for Timeseries (batch xr.Dataset operations)
"""

import os
import time

import cProfile
import pstats

import numpy as np
import pandas as pd
import pytest

# Removes warning on openDNN
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import xarray as xr
from blue_ml.timeseries import Timeseries
from blue_ml.timeseries.transforms import (
    MinMaxScaler,
    StandardScaler,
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


# ============================================================================
# Fixtures for performance tests
# ============================================================================


def create_synthetic_timeseries(
    n_features: int = 50,
    n_targets: int = 1,
    n_timesteps: int = 1000,
    seed: int = 42,
) -> Timeseries:
    """Create a synthetic timeseries for performance testing.

    Parameters
    ----------
    n_features : int
        Number of feature columns
    n_targets : int
        Number of target columns
    n_timesteps : int
        Number of time steps
    seed : int
        Random seed for reproducibility

    Returns
    -------
    Timeseries
        A timeseries with the specified dimensions
    """
    np.random.seed(seed)

    time_index = pd.date_range(start="2020-01-01", periods=n_timesteps, freq="h")
    feature_names = [f"feature_{i}" for i in range(n_features)]
    target_names = [f"target_{i}" for i in range(n_targets)]

    # Create random data
    feature_data = np.random.randn(n_timesteps, n_features)
    target_data = np.random.randn(n_timesteps, n_targets)

    # Create DataFrames
    df_features = pd.DataFrame(feature_data, index=time_index, columns=feature_names)
    df_targets = pd.DataFrame(target_data, index=time_index, columns=target_names)

    # Create Timeseries using the correct API
    ts = Timeseries(features=df_features, targets=df_targets)

    return ts


# ============================================================================
# Performance regression tests
# ============================================================================


class TestIncludeLaggedFeaturesPerformance:
    """Performance tests for IncludeLaggedFeatures transform.

    Issue #73 reported that IncludeLaggedFeatures was 10x slower due to
    calling xr.merge for every item individually. The fix in PR #82
    batches items into a single xr.Dataset before adding.
    """

    @pytest.mark.perf_basic
    def test_lagged_features_performance_basic(self):
        """Basic performance test: 10 features × 5 lags = 50 new items."""
        n_features, n_lags, max_time_seconds = 10, 5, 2.0
        ts = create_synthetic_timeseries(n_features=n_features, n_timesteps=500)
        lags = list(range(-n_lags, 0))
        feature_names = ts.features.names

        transformer = IncludeLaggedFeatures(items=feature_names, lags=lags)

        start_time = time.perf_counter()
        _ = transformer.transform(ts)
        elapsed_time = time.perf_counter() - start_time

        assert elapsed_time < max_time_seconds, (
            f"IncludeLaggedFeatures took {elapsed_time:.2f}s for {n_features} features "
            f"× {n_lags} lags, expected < {max_time_seconds}s. "
            "Possible performance regression (see issue #73)."
        )

    @pytest.mark.perf_advanced
    @pytest.mark.parametrize(
        "n_features,n_lags,max_time_seconds",
        [
            (50, 5, 5.0),  # 50 features × 5 lags = 250 new items
            (100, 3, 8.0),  # 100 features × 3 lags = 300 new items
        ],
    )
    def test_lagged_features_performance_advanced(
        self, n_features: int, n_lags: int, max_time_seconds: float
    ):
        """Advanced performance test with larger datasets.

        This test catches the regression from issue #73 where each lagged
        feature was added individually via xr.merge, causing O(n²) behavior.
        """
        ts = create_synthetic_timeseries(n_features=n_features, n_timesteps=500)
        lags = list(range(-n_lags, 0))
        feature_names = ts.features.names

        transformer = IncludeLaggedFeatures(items=feature_names, lags=lags)

        start_time = time.perf_counter()
        _ = transformer.transform(ts)
        elapsed_time = time.perf_counter() - start_time

        assert elapsed_time < max_time_seconds, (
            f"IncludeLaggedFeatures took {elapsed_time:.2f}s for {n_features} features "
            f"× {n_lags} lags, expected < {max_time_seconds}s. "
            "Possible performance regression (see issue #73)."
        )


@pytest.mark.perf_advanced
class TestScalerPerformance:
    """Performance tests for scaler transforms.

    Issue #73 reported that scalers on 400+ item datasets took indefinitely
    long due to _replace_ts_values calling ts._add_items which in turn
    called xr.merge for every item individually.
    """

    @pytest.mark.parametrize(
        "scaler_class,n_features,max_time_seconds",
        [
            (MinMaxScaler, 50, 2.0),
            (MinMaxScaler, 100, 4.0),
            (MinMaxScaler, 200, 8.0),
            (StandardScaler, 50, 2.0),
            (StandardScaler, 100, 4.0),
            (StandardScaler, 200, 8.0),
        ],
    )
    def test_scaler_performance(self, scaler_class, n_features: int, max_time_seconds: float):
        """Test that scalers complete within time limit.

        This test catches the regression from issue #73 where each scaled
        item was added individually via xr.merge.
        """
        ts = create_synthetic_timeseries(n_features=n_features, n_timesteps=1000)

        scaler = scaler_class()

        start_time = time.perf_counter()
        scaler.fit(ts)
        _ = scaler.transform(ts)
        elapsed_time = time.perf_counter() - start_time

        assert elapsed_time < max_time_seconds, (
            f"{scaler_class.__name__} took {elapsed_time:.2f}s for {n_features} features, "
            f"expected < {max_time_seconds}s. "
            "Possible performance regression (see issue #73)."
        )

    @pytest.mark.parametrize(
        "n_features,max_time_seconds",
        [
            (50, 2.0),
            (100, 4.0),
        ],
    )
    def test_scaler_inverse_transform_performance(
        self, n_features: int, max_time_seconds: float
    ):
        """Test that scaler inverse_transform completes within time limit."""
        ts = create_synthetic_timeseries(n_features=n_features, n_timesteps=1000)

        scaler = MinMaxScaler()
        scaler.fit(ts)
        ts_scaled = scaler.transform(ts)

        start_time = time.perf_counter()
        _ = scaler.inverse_transform(ts_scaled)
        elapsed_time = time.perf_counter() - start_time

        assert elapsed_time < max_time_seconds, (
            f"MinMaxScaler.inverse_transform took {elapsed_time:.2f}s for {n_features} "
            f"features, expected < {max_time_seconds}s. "
            "Possible performance regression (see issue #73)."
        )


@pytest.mark.perf_advanced
class TestPipelinePerformance:
    """Performance tests for full pipeline operations."""

    def test_pipeline_with_many_features(self):
        """Test a realistic pipeline with many features completes in reasonable time.

        This is an integration test that exercises multiple transforms together,
        similar to the original issue #73 report.
        """
        ts = create_synthetic_timeseries(n_features=20, n_targets=1, n_timesteps=500)
        feature_names = ts.features.names

        pipeline_steps = [
            ("lags", IncludeLaggedFeatures(items=feature_names[:10], lags=[-3, -2, -1])),
            ("dropna", DropNaN()),
            ("minmax", MinMaxScaler()),
        ]
        pipeline = BluePipeline(pipeline_steps)

        start_time = time.perf_counter()
        _ = pipeline.fit_transform(ts)
        elapsed_time = time.perf_counter() - start_time

        max_time_seconds = 5.0
        assert elapsed_time < max_time_seconds, (
            f"Pipeline took {elapsed_time:.2f}s, expected < {max_time_seconds}s. "
            "Possible performance regression in one of the transforms."
        )


@pytest.mark.perf_advanced
class TestItemAssignmentPerformance:
    """Performance tests for item assignment operations.

    These tests verify that direct item assignment (x[item] = values) is
    efficient and doesn't trigger expensive xr.merge operations.
    """

    def test_item_assignment_many_items(self):
        """Test that assigning values to many items is efficient."""
        ts = create_synthetic_timeseries(n_features=100, n_timesteps=1000)

        start_time = time.perf_counter()
        for name in ts.features.names:
            # Simulate what scalers do: modify values in place
            ts[name] = ts[name].values * 2.0
        elapsed_time = time.perf_counter() - start_time

        max_time_seconds = 2.0
        assert elapsed_time < max_time_seconds, (
            f"Item assignment took {elapsed_time:.2f}s for 100 items, "
            f"expected < {max_time_seconds}s. "
            "Item assignment should be O(n), not O(n²)."
        )


# ============================================================================
# Legacy tests (rely on external data)
# ============================================================================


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
