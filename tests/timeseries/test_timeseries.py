import numpy as np
from blue_ml import Timeseries

from typing import List


class TestInit:
    def test_from_dataframe(self, targets_as_df, features_as_df):
        ts = Timeseries(features=features_as_df, targets=targets_as_df)
        assert ts["a"].values[0] == features_as_df["a"].values[0]


class TestAttributeAccess:
    def test_access_features(self, simple_timeseries, features_as_df):
        assert np.all(simple_timeseries.features.values == features_as_df.values)

    def test_access_targets(self, simple_timeseries, targets_as_df):
        assert np.all(simple_timeseries.targets.values == targets_as_df.values)

    def test_access_attrs(self, simple_timeseries):
        assert simple_timeseries["a"].attrs["k_test"] == "v_test"
        assert "k_test" in simple_timeseries["a"].attrs.keys()
        assert "k_test" in simple_timeseries.features["a"].attrs.keys()

    def test_names(self, simple_timeseries, simple_feature_names, simple_target_names):
        assert np.all(simple_timeseries.features.names == simple_feature_names)
        assert np.all(simple_timeseries.targets.names == simple_target_names)
        assert np.all(
            simple_timeseries.names == simple_feature_names + simple_target_names
        )

    def test_time(self, simple_timeseries, time_index):
        assert np.all(simple_timeseries.time == time_index)
        assert np.all(simple_timeseries.features.time == time_index)
        assert np.all(simple_timeseries.targets.time == time_index)

    def test_id(
        self,
        simple_timeseries: Timeseries,
        simple_feature_names: List[str],
        simple_target_names,
    ):
        assert simple_timeseries.contains_item(
            simple_feature_names[0], item_class="feature"
        )
        assert simple_timeseries.contains_item(
            simple_target_names[0], item_class="target"
        )
        assert not simple_timeseries.contains_item(
            simple_target_names[0], item_class="feature"
        )
        assert not simple_timeseries.contains_item(
            simple_feature_names[0], item_class="target"
        )

        assert simple_timeseries.features.contains_item(simple_feature_names[0])
        assert not simple_timeseries.features.contains_item(simple_target_names[0])

        assert simple_timeseries.targets.contains_item(simple_target_names[0])
        assert not simple_timeseries.targets.contains_item(simple_feature_names[0])

    def test_shape(
        self,
        simple_timeseries,
        features_as_array,
        targets_as_array,
        features_and_targets_as_array,
    ):
        assert simple_timeseries.shape == features_and_targets_as_array.shape
        assert simple_timeseries.features.shape == features_as_array.shape
        assert simple_timeseries.targets.shape == targets_as_array.shape


class TestBasicOperations:
    def test_add_feature(self, simple_timeseries, arbitrary_pd_series):
        simple_timeseries.features["d"] = arbitrary_pd_series
        assert "d" in simple_timeseries.features.names

    def test_remove_feature(self, simple_timeseries):
        simple_timeseries = simple_timeseries.drop("a")
        assert "a" not in simple_timeseries.names


class TestMathOperations:
    def test_addition(self, simple_timeseries, features_as_df):
        result = simple_timeseries.features["a"] + simple_timeseries.features["b"]
        expected_result = features_as_df["a"] + features_as_df["b"]
        assert np.all(result.values == expected_result.values)

    def test_subtraction(self, simple_timeseries, features_as_df):
        result = simple_timeseries.features["c"] - simple_timeseries.features["b"]
        expected_result = features_as_df["c"] - features_as_df["b"]
        assert np.all(result.values == expected_result.values)

    def test_multiplication(self, simple_timeseries, features_as_df):
        result = simple_timeseries.features["a"] * simple_timeseries.features["c"]
        expected_result = features_as_df["a"] * features_as_df["c"]
        assert np.all(result.values == expected_result.values)

    def test_division(self, simple_timeseries, features_as_df):
        result = simple_timeseries.features["c"] / simple_timeseries.features["b"]
        expected_result = features_as_df["c"] / features_as_df["b"]
        assert np.all(result.values == expected_result.values)
