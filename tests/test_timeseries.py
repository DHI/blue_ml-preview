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
def nd_time():
    reference_time = pd.date_range(start="1/1/2018", periods=10, freq="D")
    return reference_time



class TestInit:
    def test_from_dataframe(df_fend_featuresatures, nd_targets, nd_time):
        df_features = pd.DataFrame(nd_features, index=nd_time, columns=["a", "b", "c"])
        df_targets = pd.DataFrame(nd_targets, index=nd_time, columns=["z"])

        ts = Timeseries(
            features=df_features, targets=df_targets, attrs={"a": {"test": "test"}}
        )
        assert ts["a"].values[0] == df_features["a"].values[0]

class TestAttributeAccess:
    def test_access_features(self, nd_features, nd_targets, nd_time):
        df_features = pd.DataFrame(nd_features, index=nd_time, columns=["a", "b", "c"])
        df_targets = pd.DataFrame(nd_targets, index=nd_time, columns=["z"])

        ts = Timeseries(features=df_features, targets=df_targets)
        assert np.all(ts.features.values == df_features.values)

    def test_access_targets(self, nd_features, nd_targets, nd_time):
        df_features = pd.DataFrame(nd_features, index=nd_time, columns=["a", "b", "c"])
        df_targets = pd.DataFrame(nd_targets, index=nd_time, columns=["z"])

        ts = Timeseries(features=df_features, targets=df_targets)
        assert np.all(ts.targets.values == df_targets.values)

    def test_access_attrs(self, nd_features, nd_targets, nd_time):
        df_features = pd.DataFrame(nd_features, index=nd_time, columns=["a", "b", "c"])
        df_targets = pd.DataFrame(nd_targets, index=nd_time, columns=["z"])

        ts = Timeseries(features=df_features, targets=df_targets, attrs={"a": {"test": "test"}})
        assert ts["a"].attrs["test"] == "test"

class TestBasicOperations:
    def test_add_feature(self, nd_features, nd_targets, nd_time):
        df_features = pd.DataFrame(nd_features, index=nd_time, columns=["a", "b", "c"])
        df_targets = pd.DataFrame(nd_targets, index=nd_time, columns=["z"])

        ts = Timeseries(features=df_features, targets=df_targets)
        ts.features["d"] = np.random.randn(10)
        assert "d" in ts.features.names

    def test_remove_feature(self, nd_features, nd_targets, nd_time):
        df_features = pd.DataFrame(nd_features, index=nd_time, columns=["a", "b", "c"])
        df_targets = pd.DataFrame(nd_targets, index=nd_time, columns=["z"])

        ts = Timeseries(features=df_features, targets=df_targets)
        ts = ts.drop("a")
        assert "a" not in ts.names


class TestMathOperations:
    def test_addition(self, nd_features, nd_targets, nd_time):
        df_features = pd.DataFrame(nd_features, index=nd_time, columns=["a", "b", "c"])
        df_targets = pd.DataFrame(nd_targets, index=nd_time, columns=["z"])

        ts = Timeseries(features=df_features, targets=df_targets)
        result = ts.features["a"] + ts.features["b"]
        expected_result = df_features["a"] + df_features["b"]
        assert np.all(result.values == expected_result.values)

    def test_subtraction(self, nd_features, nd_targets, nd_time):
        df_features = pd.DataFrame(nd_features, index=nd_time, columns=["a", "b", "c"])
        df_targets = pd.DataFrame(nd_targets, index=nd_time, columns=["z"])

        ts = Timeseries(features=df_features, targets=df_targets)
        result = ts.features["c"] - ts.features["b"]
        expected_result = df_features["c"] - df_features["b"]
        assert np.all(result.values == expected_result.values)

    def test_multiplication(self, nd_features, nd_targets, nd_time):
        df_features = pd.DataFrame(nd_features, index=nd_time, columns=["a", "b", "c"])
        df_targets = pd.DataFrame(nd_targets, index=nd_time, columns=["z"])

        ts = Timeseries(features=df_features, targets=df_targets)
        result = ts.features["a"] * ts.features["c"]
        expected_result = df_features["a"] * df_features["c"]
        assert np.all(result.values == expected_result.values)

    def test_division(self, nd_features, nd_targets, nd_time):
        df_features = pd.DataFrame(nd_features, index=nd_time, columns=["a", "b", "c"])
        df_targets = pd.DataFrame(nd_targets, index=nd_time, columns=["z"])

        ts = Timeseries(features=df_features, targets=df_targets)
        result = ts.features["c"] / ts.features["b"]
        expected_result = df_features["c"] / df_features["b"]
        assert np.all(result.values == expected_result.values)