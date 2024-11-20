import pytest
import mikeio
import numpy as np
import pandas as pd
from blue_ml import Timeseries

# Generate dummy data
np.random.seed(0)


@pytest.fixture
def nd_features():
    features = np.random.randn(10, 3)
    return features


@pytest.fixture
def nd_targets():
    targets = np.random.rand(10, 1)
    return targets


@pytest.fixture
def nd_all(nd_features, nd_targets):
    return np.concatenate([nd_features, nd_targets], axis=1)


@pytest.fixture
def nd_time():
    reference_time = pd.date_range(start="1/1/2018", periods=10, freq="D")
    return reference_time


@pytest.fixture
def feature_names():
    return ["a", "b", "c"]


@pytest.fixture
def target_names():
    return ["z"]


@pytest.fixture
def df_features(nd_features, nd_time, feature_names):
    return pd.DataFrame(nd_features, index=nd_time, columns=feature_names)


@pytest.fixture
def df_targets(nd_targets, nd_time, target_names):
    return pd.DataFrame(nd_targets, index=nd_time, columns=target_names)


@pytest.fixture
def ts_sample(df_features, df_targets):
    return Timeseries(
        features=df_features, targets=df_targets, attrs={"a": {"k_test": "v_test"}}
    )


@pytest.fixture
def arbitrary_vector():
    return np.random.randn(10)


class TestInit:
    def test_from_dataframe(self, df_targets, df_features):
        ts = Timeseries(features=df_features, targets=df_targets)
        assert ts["a"].values[0] == df_features["a"].values[0]


class TestAttributeAccess:
    def test_access_features(self, ts_sample, df_features):
        assert np.all(ts_sample.features.values == df_features.values)

    def test_access_targets(self, ts_sample, df_targets):
        assert np.all(ts_sample.targets.values == df_targets.values)

    def test_access_attrs(self, ts_sample):
        assert ts_sample["a"].attrs["k_test"] == "v_test"
        assert "k_test" in ts_sample["a"].attrs.keys()
        assert "k_test" in ts_sample.features["a"].attrs.keys()

    def test_names(self, ts_sample, feature_names, target_names):
        assert np.all(ts_sample.features.names == feature_names)
        assert np.all(ts_sample.targets.names == target_names)
        assert np.all(ts_sample.names == feature_names + target_names)

    def test_time(self, ts_sample, nd_time):
        assert np.all(ts_sample.time == nd_time)
        assert np.all(ts_sample.features.time == nd_time)
        assert np.all(ts_sample.targets.time == nd_time)

    def test_id(self, ts_sample, feature_names, target_names):
        assert ts_sample.is_feature(feature_names[0])
        assert ts_sample.is_target(target_names[0])
        assert not ts_sample.is_feature(target_names[0])
        assert not ts_sample.is_target(feature_names[0])

        assert ts_sample.features.is_feature(feature_names[0])
        assert not ts_sample.features.is_feature(target_names[0])
        assert not ts_sample.features.is_target(feature_names[0])
        assert not ts_sample.features.is_target(target_names[0])

        assert ts_sample.targets.is_target(target_names[0])
        assert not ts_sample.targets.is_target(feature_names[0])
        assert not ts_sample.targets.is_feature(target_names[0])
        assert not ts_sample.targets.is_feature(feature_names[0])

    def test_shape(self, ts_sample, nd_features, nd_targets, nd_all):
        assert ts_sample.shape == nd_all.shape
        assert ts_sample.features.shape == nd_features.shape
        assert ts_sample.targets.shape == nd_targets.shape


class TestBasicOperations:
    def test_add_feature(self, ts_sample, arbitrary_vector):
        ts_sample.features["d"] = arbitrary_vector
        assert "d" in ts_sample.features.names

    def test_remove_feature(self, ts_sample):
        ts_sample = ts_sample.drop("a")
        assert "a" not in ts_sample.names


class TestMathOperations:
    def test_addition(self, ts_sample, df_features):
        result = ts_sample.features["a"] + ts_sample.features["b"]
        expected_result = df_features["a"] + df_features["b"]
        assert np.all(result.values == expected_result.values)

    def test_subtraction(self, ts_sample, df_features):
        result = ts_sample.features["c"] - ts_sample.features["b"]
        expected_result = df_features["c"] - df_features["b"]
        assert np.all(result.values == expected_result.values)

    def test_multiplication(self, ts_sample, df_features):
        result = ts_sample.features["a"] * ts_sample.features["c"]
        expected_result = df_features["a"] * df_features["c"]
        assert np.all(result.values == expected_result.values)

    def test_division(self, ts_sample, df_features):
        result = ts_sample.features["c"] / ts_sample.features["b"]
        expected_result = df_features["c"] / df_features["b"]
        assert np.all(result.values == expected_result.values)
