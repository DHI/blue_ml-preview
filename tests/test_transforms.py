import mikeio
import numpy as np
import pandas as pd
import pytest

from blue_ml import Timeseries, transforms
from blue_ml.machinelearning.architectures.keras import BlueDense, BlueLSTM

# Generate dummy data
np.random.seed(0)


@pytest.fixture
def no_timesteps():
    return 10

@pytest.fixture
def nd_features(no_timesteps):
    features = np.random.randn(no_timesteps, 3)
    return features


@pytest.fixture
def nd_targets(no_timesteps):
    targets = np.random.rand(no_timesteps, 1)
    return targets


@pytest.fixture
def nd_all(nd_features, nd_targets):
    return np.concatenate([nd_features, nd_targets], axis=1)



@pytest.fixture
def nd_time(no_timesteps):
    reference_time = pd.date_range(start="1/1/2018", periods=no_timesteps, freq="D")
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
def arbitrary_vector(no_timesteps):
    return np.random.randn(no_timesteps)


@pytest.fixture
def arbitrary_timeseries(df_features, df_targets):
    return Timeseries(features=df_features, targets=df_targets)


class TestMiscellaneous:

    def test_AppliedFunction(self,arbitrary_timeseries):

        def func(x):
            return x + 1

        trans = transforms.AppliedFunction(func)
        ts_T = trans.fit_transform(arbitrary_timeseries)

        assert isinstance(ts_T, Timeseries)

    def test_IncludeTemporalDifference(self,arbitrary_timeseries):
        raise NotImplementedError()

    def test_IncludeCorrelatedLaggedFeatures(self,arbitrary_timeseries):
        raise NotImplementedError()

    def test_IncludeLaggedFeatures(self,arbitrary_timeseries):
        raise NotImplementedError()

    def test_ReplaceZerosWithValue(self,arbitrary_timeseries):
        raise NotImplementedError()

    def test_FFTHarmonics(self,arbitrary_timeseries):
        raise NotImplementedError()

    def test_DecomposeDirections(self,arbitrary_timeseries):
        raise NotImplementedError()

    def test_Scale(self,arbitrary_timeseries):
        raise NotImplementedError()

    def test_AssertNames(self,arbitrary_timeseries):
        raise NotImplementedError()

    def test_Resample(self,arbitrary_timeseries):
        raise NotImplementedError()


    def test_FillMissing(self,arbitrary_timeseries):
        raise NotImplementedError()

    def test_DropNaN(self,arbitrary_timeseries):
        raise NotImplementedError()

    def test_DropVars(self,arbitrary_timeseries):
        raise NotImplementedError()




class TestScalers:

    def test_fit_transform(self, arbitrary_timeseries):


        trans_lst = [
            transforms.StandardScaler(),
            transforms.MinMaxScaler(),
            transforms.RobustScaler(),
            transforms.MaxAbsScaler(),
            transforms.QuantileTransformer(),
            transforms.PowerTransformer(),
        ]

        for trans in trans_lst:

            ts_T = trans.fit_transform(arbitrary_timeseries)
            ts_iT = trans.inverse_transform(ts_T)

            assert isinstance(ts_T, Timeseries)
            assert isinstance(ts_iT, Timeseries)
            assert ts_T.names == arbitrary_timeseries.names
            assert ts_iT.names == arbitrary_timeseries.names
            assert np.allclose(arbitrary_timeseries.features.values, ts_iT.features.values)

