"""Tests for time alignment issues when features and targets have different time axes.

This test file demonstrates and documents the time alignment issue where:
- Features and targets with different time axes are combined using outer join
- The Timeseries representation shows the total time axis (outer join)
- But drilling down to ts.features/targets shows fewer timesteps for each
- This creates a confusing/misleading user experience
"""

import numpy as np
import pandas as pd
import pytest
from blue_ml import Timeseries


@pytest.fixture
def features_10_timesteps():
    """Features with 10 timesteps starting from 2020-01-01."""
    time_index = pd.date_range(start="2020-01-01", periods=10, freq="D")
    data = np.random.randn(10, 2)
    return pd.DataFrame(data, index=time_index, columns=["feature_a", "feature_b"])


@pytest.fixture
def targets_5_timesteps_early():
    """Targets with 5 timesteps at the beginning of features range (2020-01-01 to 2020-01-05)."""
    time_index = pd.date_range(start="2020-01-01", periods=5, freq="D")
    data = np.random.randn(5, 1)
    return pd.DataFrame(data, index=time_index, columns=["target_z"])


@pytest.fixture
def targets_5_timesteps_late():
    """Targets with 5 timesteps at the end of features range (2020-01-06 to 2020-01-10)."""
    time_index = pd.date_range(start="2020-01-06", periods=5, freq="D")
    data = np.random.randn(5, 1)
    return pd.DataFrame(data, index=time_index, columns=["target_z"])


@pytest.fixture
def targets_5_timesteps_no_overlap():
    """Targets with 5 timesteps that do NOT overlap with features at all (2020-01-15 to 2020-01-19)."""
    time_index = pd.date_range(start="2020-01-15", periods=5, freq="D")
    data = np.random.randn(5, 1)
    return pd.DataFrame(data, index=time_index, columns=["target_z"])


@pytest.fixture
def targets_8_timesteps_partial_overlap():
    """Targets with 8 timesteps that partially overlap with features (2020-01-05 to 2020-01-12)."""
    time_index = pd.date_range(start="2020-01-05", periods=8, freq="D")
    data = np.random.randn(8, 1)
    return pd.DataFrame(data, index=time_index, columns=["target_z"])


class TestTimeAlignmentIssue:
    """Tests documenting the time alignment issue between features and targets."""

    def test_misaligned_time_axes_shows_outer_join_in_repr(
        self, features_10_timesteps, targets_5_timesteps_early
    ):
        """
        Test that demonstrates the core issue: Timeseries repr shows outer join time axis,
        but individual features/targets have different (fewer) timesteps.
        
        This is confusing because the user sees a 10-timestep Timeseries,
        but features actually have 10 timesteps while targets only have 5.
        """
        ts = Timeseries(features=features_10_timesteps, targets=targets_5_timesteps_early)

        # The Timeseries shows 10 timesteps (outer join of 10 feature steps + 5 target steps)
        assert ts.n_time == 10, "Timeseries should show outer join (10 timesteps)"

        # But the individual features and targets have different lengths
        assert ts.features.n_time == 10, "Features should have 10 timesteps"
        assert ts.targets.n_time == 5, "Targets should only have 5 timesteps"

        # This is the core issue: ts.n_time != ts.features.n_time or ts.targets.n_time
        # for at least one of them, creating confusion
        assert ts.n_time != ts.targets.n_time, (
            "This demonstrates the issue: Timeseries shows 10 timesteps "
            "but targets only has 5"
        )

    def test_misaligned_time_axes_with_late_targets(
        self, features_10_timesteps, targets_5_timesteps_late
    ):
        """
        Test misalignment when targets start after features.
        """
        ts = Timeseries(features=features_10_timesteps, targets=targets_5_timesteps_late)

        # Timeseries shows 10 timesteps (full range)
        assert ts.n_time == 10

        # Individual components have different lengths
        assert ts.features.n_time == 10
        assert ts.targets.n_time == 5

        # Verify the time axes are different
        assert not ts.features.time.equals(ts.targets.time)

    def test_no_overlap_between_features_and_targets(
        self, features_10_timesteps, targets_5_timesteps_no_overlap
    ):
        """
        Test the extreme case where features and targets have NO overlapping timesteps.
        
        This creates a particularly confusing situation where:
        - Timeseries shows 15 timesteps (outer join)
        - Features have 10 timesteps
        - Targets have 5 timesteps
        - There are NO valid training samples (no overlapping time)
        """
        ts = Timeseries(
            features=features_10_timesteps, targets=targets_5_timesteps_no_overlap
        )

        # Timeseries shows 15 timesteps (outer join: 10 + 5 with no overlap)
        assert ts.n_time == 15, "Outer join should produce 15 timesteps when no overlap"

        # Individual components have their original lengths
        assert ts.features.n_time == 10
        assert ts.targets.n_time == 5

        # Check that time ranges don't overlap
        features_time_set = set(ts.features.time)
        targets_time_set = set(ts.targets.time)
        overlap = features_time_set.intersection(targets_time_set)
        assert len(overlap) == 0, "There should be no overlapping timesteps"

    def test_partial_overlap_between_features_and_targets(
        self, features_10_timesteps, targets_8_timesteps_partial_overlap
    ):
        """
        Test partial overlap where features and targets share some but not all timesteps.
        """
        ts = Timeseries(
            features=features_10_timesteps, targets=targets_8_timesteps_partial_overlap
        )

        # Features: 2020-01-01 to 2020-01-10 (10 days)
        # Targets: 2020-01-05 to 2020-01-12 (8 days)
        # Outer join: 2020-01-01 to 2020-01-12 (12 days)
        assert ts.n_time == 12, "Outer join should produce 12 timesteps"

        assert ts.features.n_time == 10
        assert ts.targets.n_time == 8

        # Check overlap
        features_time_set = set(ts.features.time)
        targets_time_set = set(ts.targets.time)
        overlap = features_time_set.intersection(targets_time_set)
        # Overlap should be 2020-01-05 to 2020-01-10 (6 days)
        assert len(overlap) == 6, "Should have 6 overlapping timesteps"

    def test_as_xarray_uses_outer_join(
        self, features_10_timesteps, targets_5_timesteps_early
    ):
        """
        Test that as_xarray() produces a dataset with outer-joined time axis,
        which means NaN values are introduced for non-overlapping timesteps.
        """
        ts = Timeseries(features=features_10_timesteps, targets=targets_5_timesteps_early)
        ds = ts.as_xarray()

        # The merged dataset has 10 timesteps
        assert len(ds.time) == 10

        # Target values should have NaN for timesteps 6-10 (indices 5-9)
        target_values = ds["target_z"].values
        assert not np.isnan(target_values[:5]).any(), "First 5 target values should not be NaN"
        assert np.isnan(target_values[5:]).all(), "Last 5 target values should be NaN"

    def test_time_property_returns_outer_join_time(
        self, features_10_timesteps, targets_5_timesteps_early
    ):
        """
        Test that ts.time returns the outer-joined time axis, not the intersection.
        """
        ts = Timeseries(features=features_10_timesteps, targets=targets_5_timesteps_early)

        # ts.time should return the full outer-joined time
        assert len(ts.time) == 10

        # But this might be misleading if user expects it to be the valid training range
        # (which would be only 5 timesteps where both features and targets exist)

    def test_to_dataframe_contains_nans_for_misaligned_data(
        self, features_10_timesteps, targets_5_timesteps_early
    ):
        """
        Test that to_dataframe() shows NaN values for misaligned timesteps.
        """
        ts = Timeseries(features=features_10_timesteps, targets=targets_5_timesteps_early)
        df = ts.to_dataframe()

        # DataFrame has 10 rows (outer join)
        assert len(df) == 10

        # Target column has NaN for last 5 rows
        target_col = df["target_z"]
        assert not target_col.iloc[:5].isna().any()
        assert target_col.iloc[5:].isna().all()


class TestTimeAlignmentValidation:
    """Tests for potential validation/warning mechanisms."""

    def test_warning_raised_for_misaligned_time_axes(
        self, features_10_timesteps, targets_5_timesteps_early
    ):
        """
        Test that a warning is raised when features and targets have different time axes.
        """
        import warnings

        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            ts = Timeseries(
                features=features_10_timesteps, targets=targets_5_timesteps_early
            )

            # Check that exactly one UserWarning was raised
            user_warnings = [x for x in w if issubclass(x.category, UserWarning)]
            assert len(user_warnings) == 1

            # Check the warning message contains useful info
            warning_msg = str(user_warnings[0].message)
            assert "Features: 10 timesteps" in warning_msg
            assert "Targets: 5 timesteps" in warning_msg
            assert "Overlap: 5 timesteps" in warning_msg

    def test_warning_raised_for_no_overlap(
        self, features_10_timesteps, targets_5_timesteps_no_overlap
    ):
        """
        Test that a more severe warning is raised when there is NO overlap.
        """
        import warnings

        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            ts = Timeseries(
                features=features_10_timesteps, targets=targets_5_timesteps_no_overlap
            )

            user_warnings = [x for x in w if issubclass(x.category, UserWarning)]
            assert len(user_warnings) == 1

            warning_msg = str(user_warnings[0].message)
            assert "NO overlapping timesteps" in warning_msg
            assert "cannot be used for supervised learning" in warning_msg

    def test_no_warning_when_aligned(self, features_10_timesteps):
        """
        Test that no warning is raised when features and targets are perfectly aligned.
        """
        import warnings

        # Create targets with same time axis as features
        targets_aligned = features_10_timesteps[["feature_a"]].rename(
            columns={"feature_a": "target_z"}
        )

        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            ts = Timeseries(features=features_10_timesteps, targets=targets_aligned)

            # Filter for our specific UserWarning about time alignment
            alignment_warnings = [
                x
                for x in w
                if issubclass(x.category, UserWarning)
                and "time axes" in str(x.message).lower()
            ]
            assert len(alignment_warnings) == 0

    def test_is_time_aligned_property_should_exist(
        self, features_10_timesteps, targets_5_timesteps_early
    ):
        """
        Suggest: Timeseries should have a property to check if features and targets
        are time-aligned (have the same time axis).
        """
        ts = Timeseries(features=features_10_timesteps, targets=targets_5_timesteps_early)

        # This is a proposed feature - currently doesn't exist
        # The test documents what the expected behavior should be
        features_time = set(ts.features.time)
        targets_time = set(ts.targets.time)

        is_aligned = features_time == targets_time
        assert not is_aligned, "Features and targets should NOT be aligned in this test"

    def test_overlap_count_useful_for_ml(
        self, features_10_timesteps, targets_8_timesteps_partial_overlap
    ):
        """
        Document that users need a way to know how many valid training samples exist
        (i.e., timesteps where both features AND targets have data).
        """
        ts = Timeseries(
            features=features_10_timesteps, targets=targets_8_timesteps_partial_overlap
        )

        # Calculate overlap manually
        features_time_set = set(ts.features.time)
        targets_time_set = set(ts.targets.time)
        valid_timesteps = features_time_set.intersection(targets_time_set)

        # This is what users need to know for ML training
        n_valid_samples = len(valid_timesteps)
        assert n_valid_samples == 6

        # But ts.n_time shows 12 (outer join), which is misleading for ML use
        assert ts.n_time == 12
        assert ts.n_time != n_valid_samples
