import numpy as np
import pandas as pd
import pytest

from blue_ml import Timeseries, transforms, CONFIG

CONFIG.strict_source_seperator = False

# Generate dummy data
np.random.seed(0)


@pytest.fixture
def no_timesteps():
    return 1000

@pytest.fixture
def nd_features(no_timesteps):
    features = np.random.randn(no_timesteps, 3)
    return features

@pytest.fixture
def nd_features_zerosnans(nd_features):
    nd_features_zerosnans = np.where(nd_features > 0.9,np.nan, nd_features)
    nd_features_zerosnans = np.where(nd_features < -0.98,0, nd_features_zerosnans)
    return nd_features_zerosnans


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
def df_features_zerosnans(nd_features_zerosnans, nd_time, feature_names):
    return pd.DataFrame(nd_features_zerosnans, index=nd_time, columns=feature_names)


@pytest.fixture
def df_targets(nd_targets, nd_time, target_names):
    return pd.DataFrame(nd_targets, index=nd_time, columns=target_names)


@pytest.fixture
def ts_sample(df_features, df_targets):
    return Timeseries(
        features=df_features, targets=df_targets, attrs={"a": {"k_test": "v_test"}}
    )

@pytest.fixture
def ts_zerosnans(df_features_zerosnans, df_targets):
    return Timeseries(
        features=df_features_zerosnans, targets=df_targets, attrs={"a": {"k_test": "v_test"}}
    )

@pytest.fixture
def arbitrary_vector(no_timesteps):
    return np.random.randn(no_timesteps)


class TestTransforms:

    def test_AppliedFunction(self,ts_sample):

        def func(x):
            return x *-1

        trans = transforms.AppliedFunction(func)
        ts_T = trans.fit_transform(ts_sample)

        assert isinstance(ts_T, Timeseries)
        assert np.allclose(ts_T.values*-1 - ts_sample.values,0)

    def test_IncludeTemporalDifference(self,ts_sample):
        trans = transforms.IncludeTemporalDifference()
        ts_T = trans.fit_transform(ts_sample)

        assert isinstance(ts_T, Timeseries)

    def test_IncludeCorrelatedLaggedFeatures(self,ts_sample):
        # Initialise
        trans = transforms.IncludeCorrelatedLaggedFeatures()
        # fit, transform
        ts_T = trans.fit_transform(ts_sample)

        assert isinstance(ts_T, Timeseries)

    def test_IncludeLaggedFeatures(self,ts_sample):
        # Initialise
        trans = transforms.IncludeLaggedFeatures(items=['a','z'],lags=[-6])
        # fit, transform
        ts_T = trans.fit_transform(ts_sample)

        assert isinstance(ts_T, Timeseries)
        assert 'a_T-6' in ts_T.names
        assert 'z_T-6' in ts_T.names
        assert 'b_T-6' not in ts_T.names


        # Initialise
        trans = transforms.IncludeLaggedFeatures(attr_equals={'k_test': 'v_test'},lags=[5])
        # fit, transform
        ts_T = trans.fit_transform(ts_sample)


        assert isinstance(ts_T, Timeseries)
        assert 'a_T5' in ts_T.names
        assert 'b_T5' not in ts_T.names

    def test_ReplaceZerosWithValue(self,ts_zerosnans):
        # Initialise
        trans = transforms.ReplaceZerosWithValue(items=['a','b'],value=-999)
        # fit, transform
        ts_T = trans.fit_transform(ts_zerosnans)

        assert isinstance(ts_T, Timeseries)
        assert -999 in ts_T['b'].values
        assert -999 not in ts_T['c'].values

    def test_FFTHarmonics(self,ts_sample):
        # Initialise
        trans = transforms.FFTHarmonics(items=['a'],period=3600)
        # fit, transform
        ts_T = trans.fit_transform(ts_sample)

        assert isinstance(ts_T, Timeseries)
        assert 'a_s4' in ts_T.names

    def test_DecomposeDirections(self,ts_sample):
        # Initialise
        trans = transforms.DecomposeDirections(items=['a'])
        # fit, transform
        ts_T = trans.fit_transform(ts_sample)

        assert isinstance(ts_T, Timeseries)
        assert 'a_X' in ts_T.names
        assert 'a_Y' in ts_T.names

    def test_AssertNames(self,ts_sample):
        # Initialise
        trans = transforms.AssertNames(feature_names=['a','b','c'],target_names=['z'])
        # fit, transform
        ts_T = trans.fit_transform(ts_sample)

        assert isinstance(ts_T, Timeseries)


        with pytest.raises(Exception) as e_info:
            # Initialise
            trans = transforms.AssertNames(feature_names=['this', 'should','fail'],target_names=['z'])
            # fit, transform
            ts_T = trans.fit_transform(ts_sample)

            assert isinstance(ts_T, Timeseries)

    def test_TimeAsFeature(self,ts_sample):
        # Initialise
        trans = transforms.TimeAsFeature(period='356d')
        # fit, transform
        ts_T = trans.fit_transform(ts_sample)
        
        assert isinstance(ts_T, Timeseries)
        assert 'time_cos_356d' in ts_T.names
        assert 'time_sin_356d' in ts_T.names

    def test_Resample(self,ts_sample):
        # Initialise
        trans = transforms.Resample(resample_freq='1d')
        # fit, transform
        ts_T = trans.fit_transform(ts_sample)

        assert isinstance(ts_T, Timeseries)
        assert ts_T.time.freq == pd.Timedelta('1d')

    def test_FillMissing(self,ts_zerosnans):
        # Initialise
        trans = transforms.FillMissing()
        # fit, transform
        ts_T = trans.fit_transform(ts_zerosnans)

        assert isinstance(ts_T, Timeseries)
        assert np.isnan(ts_T.values).sum() == 0

    def test_DropNaN(self,ts_zerosnans):
        # Initialise
        trans = transforms.DropNaN()
        # fit, transform
        ts_T = trans.fit_transform(ts_zerosnans)
        
        assert isinstance(ts_T, Timeseries)
        assert np.isnan(ts_T.values).sum() == 0
        assert not ts_T.report.time.is_equidistant

    def test_DropVars(self,ts_sample):
        # Initialise
        trans = transforms.DropVars(items='b')
        # fit, transform
        ts_T = trans.fit_transform(ts_sample)
        
        assert isinstance(ts_T, Timeseries)
        assert 'a' in ts_T.names
        assert 'b' not in ts_T.names

        # Initialise
        trans = transforms.DropVars(attr_equals={'k_test': 'v_test'})
        # fit, transform
        ts_T = trans.fit_transform(ts_sample)
        
        assert isinstance(ts_T, Timeseries)
        assert 'a' not in ts_T.names
        assert 'b' in ts_T.names




class TestScalers:

    def test_fit_transform(self, ts_sample):


        trans_lst = [
            transforms.StandardScaler(),
            transforms.MinMaxScaler(),
            transforms.RobustScaler(),
            transforms.MaxAbsScaler(),
            transforms.QuantileTransformer(),
            transforms.PowerTransformer(),
        ]

        for trans in trans_lst:

            ts_T = trans.fit_transform(ts_sample)
            ts_iT = trans.inverse_transform(ts_T)

            assert isinstance(ts_T, Timeseries)
            assert isinstance(ts_iT, Timeseries)
            assert ts_T.names == ts_sample.names
            assert ts_iT.names == ts_sample.names
            assert np.allclose(ts_sample.features.values, ts_iT.features.values)

