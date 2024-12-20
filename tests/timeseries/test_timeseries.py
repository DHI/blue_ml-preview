import pytest
import numpy as np
from blue_ml import Timeseries


def test_init_empty_ts(empty_ds):
    ts = Timeseries()
    assert ts._ds.equals(empty_ds)
    assert ts.features is None
    assert ts.targets is None


def test_init_from_data_as_dataset(simple_dataset):
    ts = Timeseries(simple_dataset)
    assert ts.features is None
    assert ts.targets is None
    assert ts._feature_names == []
    assert ts._target_names == []
    assert ts.attrs is None
    assert set(ts.names) == {"a", "b", "c", "z"}


def test_init_from_data_as_timeseries(simple_timeseries):
    ts = Timeseries(simple_timeseries)
    assert ts.features._ds.equals(simple_timeseries.features._ds)
    assert ts.targets._ds.equals(simple_timeseries.targets._ds)
    assert set(ts._feature_names) == {"a", "b", "c"}
    assert set(ts._target_names) == {"z"}
    assert ts.attrs == {"a": {"k_test": "v_test"}, "b": {}, "c": {}, "z": {}}
    assert set(ts.names) == {"a", "b", "c", "z"}


def test_init_with_data_without_time_coord(dataset_without_time):
    with pytest.raises(ValueError) as e_info:
        ts = Timeseries(dataset_without_time)  # noqa: F841
        assert "Time" in e_info


def test_init_from_features_and_targets_as_df(targets_as_df, features_as_df):
    ts = Timeseries(features=features_as_df, targets=targets_as_df)
    assert ts["a"].values[0] == features_as_df["a"].values[0]


@pytest.mark.skip()
def test_init_from_features_and_targets_as_mio():
    pass


def test_init_from_features_and_targets_as_ds(features_as_dataset, target_as_dataset):
    ts = Timeseries(features=features_as_dataset, targets=target_as_dataset)
    assert ts.features._ds.equals(features_as_dataset)
    assert ts.targets._ds.equals(target_as_dataset)
    assert set(ts._feature_names) == {"a", "b", "c"}
    assert set(ts._target_names) == {"z"}
    assert ts.attrs is None
    assert set(ts.names) == {"a", "b", "c", "z"}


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

    def test_contains__item(
        self,
        simple_timeseries: Timeseries,
    ):
        assert simple_timeseries.contains_item("a", item_class="feature")
        assert simple_timeseries.contains_item("z", item_class="target")
        assert not simple_timeseries.contains_item("z", item_class="feature")
        assert not simple_timeseries.contains_item("q", item_class="target")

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
        simple_timeseries.add_features(arbitrary_pd_series, names="d")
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
