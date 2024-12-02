import numpy as np
import pandas as pd
import pytest

from blue_ml import Timeseries, transforms, CONFIG

CONFIG.strict_source_seperator = False


class TestTransforms:

    def test_AppliedFunction(self, simple_timeseries):

        def func(x):
            return x * -1

        trans = transforms.AppliedFunction(func)
        ts_T = trans.fit_transform(simple_timeseries)

        assert isinstance(ts_T, Timeseries)
        assert np.allclose(ts_T.values * -1 - simple_timeseries.values, 0)

    def test_IncludeTemporalDifference(self, simple_timeseries):
        trans = transforms.IncludeTemporalDifference()
        ts_T = trans.fit_transform(simple_timeseries)

        assert isinstance(ts_T, Timeseries)

    def test_CrossCorrelatedFeatures(self, simple_timeseries):
        # Initialise
        trans = transforms.CrossCorrelatedFeatures()
        # fit, transform
        ts_T = trans.fit_transform(simple_timeseries)

        assert isinstance(ts_T, Timeseries)

    def test_ReplaceZerosWithValue(self, simple_timeseries_with_nans):
        # Initialise
        trans = transforms.ReplaceZerosWithValue(items=["a", "b"], value=-999)
        # fit, transform
        ts_T = trans.fit_transform(simple_timeseries_with_nans)

        assert isinstance(ts_T, Timeseries)
        assert -999 in ts_T["b"].values
        assert -999 not in ts_T["c"].values

    def test_FFTHarmonics(self, simple_timeseries):
        # TODO: Faulty test, it SOMETIMES fails
        trans = transforms.FFTHarmonics(items=["a"], period=3600)
        ts_T = trans.fit_transform(simple_timeseries)

        assert isinstance(ts_T, Timeseries)
        assert "a_s4" in ts_T.names

    def test_DecomposeDirections(self, simple_timeseries):
        # Initialise
        trans = transforms.DecomposeDirections(items=["a"])
        # fit, transform
        ts_T = trans.fit_transform(simple_timeseries)

        assert isinstance(ts_T, Timeseries)
        assert "a_X" in ts_T.names
        assert "a_Y" in ts_T.names

    def test_AssertNames(self, simple_timeseries):
        # Initialise
        trans = transforms.AssertNames(feature_names=["a", "b", "c"], target_names=["z"])
        # fit, transform
        ts_T = trans.fit_transform(simple_timeseries)

        assert isinstance(ts_T, Timeseries)

        with pytest.raises(Exception) as e_info:
            # Initialise
            trans = transforms.AssertNames(feature_names=["this", "should", "fail"], target_names=["z"])
            # fit, transform
            ts_T = trans.fit_transform(simple_timeseries)

            assert isinstance(ts_T, Timeseries)

    def test_TimeAsFeature(self, simple_timeseries):
        # Initialise
        trans = transforms.TimeAsFeature(period="356d")
        # fit, transform
        ts_T = trans.fit_transform(simple_timeseries)

        assert isinstance(ts_T, Timeseries)
        assert "time_cos_356d" in ts_T.names
        assert "time_sin_356d" in ts_T.names

    def test_Resample(self, simple_timeseries):
        # Initialise
        trans = transforms.Resample(resample_freq="1d")
        # fit, transform
        ts_T = trans.fit_transform(simple_timeseries)

        assert isinstance(ts_T, Timeseries)
        assert ts_T.time.freq == pd.Timedelta("1d")

    def test_FillMissing(self, simple_timeseries_with_nans):
        # Initialise
        trans = transforms.FillMissing()
        # fit, transform
        ts_T = trans.fit_transform(simple_timeseries_with_nans)

        assert isinstance(ts_T, Timeseries)
        assert np.isnan(ts_T.values).sum() == 0

    def test_DropNaN(self, simple_timeseries_with_nans):
        # Initialise
        trans = transforms.DropNaN()
        # fit, transform
        ts_T = trans.fit_transform(simple_timeseries_with_nans)

        assert isinstance(ts_T, Timeseries)
        assert np.isnan(ts_T.values).sum() == 0
        assert not ts_T.report.time.is_equidistant

    def test_DropVars(self, simple_timeseries_with_nans):
        # Initialise
        trans = transforms.DropVars(items="b")
        # fit, transform
        ts_T = trans.fit_transform(simple_timeseries_with_nans)

        assert isinstance(ts_T, Timeseries)
        assert "a" in ts_T.names
        assert "b" not in ts_T.names

        # Initialise
        trans = transforms.DropVars(attr_equals={"k_test": "v_test"})
        # fit, transform
        ts_T = trans.fit_transform(simple_timeseries_with_nans)

        assert isinstance(ts_T, Timeseries)
        assert "a" not in ts_T.names
        assert "b" in ts_T.names


class TestScalers:

    def test_fit_transform(self, simple_timeseries):

        trans_lst = [
            transforms.StandardScaler(),
            transforms.MinMaxScaler(),
            transforms.RobustScaler(),
            transforms.MaxAbsScaler(),
            transforms.QuantileTransformer(),
            transforms.PowerTransformer(),
        ]

        for trans in trans_lst:

            ts_T = trans.fit_transform(simple_timeseries)
            ts_iT = trans.inverse_transform(ts_T)

            assert isinstance(ts_T, Timeseries)
            assert isinstance(ts_iT, Timeseries)
            assert ts_T.names == simple_timeseries.names
            assert ts_iT.names == simple_timeseries.names
            assert np.allclose(simple_timeseries.features.values, ts_iT.features.values)
