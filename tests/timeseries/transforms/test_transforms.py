import numpy as np
import pytest

from blue_ml import Timeseries
from blue_ml.timeseries import transforms
from blue_ml.timeseries.transforms import (
    AppliedFunction,
    FFTHarmonics,
    ReplaceZerosWithValue,
    DecomposeDirections,
    IncludeTemporalDifference,
    StandardScaler,
    MinMaxScaler,
    RobustScaler,
    MaxAbsScaler,
    QuantileTransformer,
    PowerTransformer,
    Resample,
    TimeAsFeature,
    AssertNames,
    DropNaN,
    DropVars,
    FillMissing,
    IncludeLaggedFeatures,
)
from blue_ml.timeseries.transforms._base_class import select_items_from_attrs


def test_select_items_from_single_attrs(simple_timeseries_with_attrs, attrs_item_b):
    selected_items = select_items_from_attrs(simple_timeseries_with_attrs, attrs_item_b)
    assert selected_items == ["b"]


def test_select_items_from_multiple_attrs_values(
    simple_timeseries_with_attrs, attrs_item_a_b
):
    selected_items = select_items_from_attrs(
        simple_timeseries_with_attrs, attrs_item_a_b
    )
    assert selected_items == ["a", "b"]


def test_select_no_items_from_attrs(simple_timeseries, attrs_item_b):
    with pytest.raises(ValueError) as e:
        select_items_from_attrs(simple_timeseries, attrs_item_b)
    assert "No items" in str(e)


def test_generic_load_items_as_str():
    transformer = AppliedFunction(np.negative, items="a")

    assert transformer.attr_equals is None
    assert transformer.items == ["a"]


def test_generic_load_items_as_list():
    transformer = AppliedFunction(np.negative, items=["a", "b"])

    assert transformer.attr_equals is None
    assert transformer.items == ["a", "b"]


def test_generic_load_faulty_items():
    with pytest.raises(ValueError) as e:
        AppliedFunction(np.negative, items=1)
    assert "must be a string" in str(e)


def test_generic_load_attr_equals():
    transformer = AppliedFunction(np.negative, attr_equals={"k_test": "value_1"})

    assert transformer.attr_equals == {"k_test": "value_1"}
    assert transformer.items is None


def test_generic_load_both_items_and_attr_equals():
    with pytest.raises(ValueError) as e:
        AppliedFunction(np.negative, items="a", attr_equals={"k_test": "value_1"})
    assert "Not both" in str(e)


@pytest.mark.parametrize(
    "attr_equals", [{"k_test": "value_1000"}, {"w_test": "value_1"}]
)
def test_generic_load_not_found_attrs(simple_timeseries_with_attrs, attr_equals):
    transformer = AppliedFunction(np.negative, attr_equals=attr_equals)
    transformer.fit()
    with pytest.raises(ValueError) as e:
        transformer.transform(simple_timeseries_with_attrs)
    assert "matching attributes" in str(e)


def test_limited_load_items_as_str():
    transformer = DecomposeDirections(items="a")

    assert transformer.attr_equals is None
    assert transformer.items == ["a"]


def test_limited_load_items_as_list():
    transformer = DecomposeDirections(items=["a", "b"])
    assert transformer.attr_equals is None
    assert transformer.items == ["a", "b"]


@pytest.mark.parametrize(
    "transformer_class", [DecomposeDirections, ReplaceZerosWithValue]
)
def test_load_too_many_items(transformer_class, simple_timeseries):
    transformer = transformer_class(items=["a", "b", "l", "m", "n"])
    with pytest.raises(ValueError) as e:
        transformer.fit_transform(simple_timeseries)
    assert "Too many" in str(e)
    assert "'l'" in str(e)
    assert "'m'" in str(e)
    assert "'n'" in str(e)


def test_limited_load_faulty_items():
    with pytest.raises(ValueError) as e:
        DecomposeDirections(items=["a", 1])
    assert "must be a string" in str(e)


def test_limited_load_with_empty_arguments():
    with pytest.raises(ValueError) as e:
        DecomposeDirections(DecomposeDirections)
    assert "Either" in str(e)


def test_limited_load_attr_equals():
    transformer = DecomposeDirections(attr_equals={"k_test": "value_1"})

    assert transformer.attr_equals == {"k_test": "value_1"}
    assert transformer.items is None


class TestAppliedFunction:
    def test_returns_timeseries(
        self, simple_timeseries, initialized_applied_fun_transformer
    ):
        transformed_ts = initialized_applied_fun_transformer.fit_transform(
            simple_timeseries
        )
        assert isinstance(transformed_ts, Timeseries)

    def test_returns_same_order(
        self, simple_timeseries, initialized_applied_fun_transformer
    ):
        transformed_ts = initialized_applied_fun_transformer.fit_transform(
            simple_timeseries
        )
        assert transformed_ts.names == simple_timeseries.names

    def test_transform_all(
        self, timeseries_of_integers, initialized_applied_fun_transformer
    ):
        transformed_ts = initialized_applied_fun_transformer.fit_transform(
            timeseries_of_integers
        )
        assert all(transformed_ts["a"].values == np.array([-1, -2, -5, -1, -1, -3]))
        assert all(transformed_ts["b"].values == np.array([-3, -1, -2, -1, -5, -1]))
        assert all(transformed_ts["c"].values == np.array([-7, -5, -2, -1, -3, -1]))

    def test_transform_some(self, timeseries_of_integers):
        transformer = AppliedFunction(np.negative, items=["a", "b"])
        transformed_ts = transformer.fit_transform(timeseries_of_integers)
        assert all(transformed_ts["a"].values == np.array([-1, -2, -5, -1, -1, -3]))
        assert all(transformed_ts["b"].values == np.array([-3, -1, -2, -1, -5, -1]))
        assert all(transformed_ts["c"].values == np.array([7, 5, 2, 1, 3, 1]))

    def test_keep_attrs(self, simple_timeseries_with_attrs):
        transformer = AppliedFunction(np.negative, items=["a", "b"])
        transformed_ts = transformer.fit_transform(simple_timeseries_with_attrs)
        assert transformed_ts.attrs == {
            "a": {"k_test": "value_1"},
            "b": {"k_test": "value_2"},
        }

    def test_update_attrs(self, simple_timeseries_with_attrs):
        transformer = AppliedFunction(
            np.negative,
            items=["a", "b"],
            new_attrs={"other_k": "value_3"},
        )
        transformed_ts = transformer.fit_transform(simple_timeseries_with_attrs)
        assert transformed_ts.attrs == {
            "a": {"k_test": "value_1", "other_k": "value_3"},
            "b": {"k_test": "value_2", "other_k": "value_3"},
        }


class TestReplaceZeroWithValue:
    def test_returns_timeseries(self, simple_timeseries):
        transformer = ReplaceZerosWithValue()
        transformed_ts = transformer.fit_transform(simple_timeseries)
        assert isinstance(transformed_ts, Timeseries)

    def test_returns_same_order(self, simple_timeseries):
        transformer = ReplaceZerosWithValue()
        transformed_ts = transformer.fit_transform(simple_timeseries)
        assert transformed_ts.names == simple_timeseries.names

    @pytest.mark.parametrize("value", [47, -999])
    def test_transformation_with_value(self, value, simple_timeseries_with_zeros):
        transformer = ReplaceZerosWithValue(value=value)
        transformed_ts = transformer.fit_transform(simple_timeseries_with_zeros)
        assert value in transformed_ts["a"].values
        assert value not in transformed_ts["b"].values
        assert value in transformed_ts["c"].values

    def test_default_value(self, simple_timeseries_with_zeros):
        transformer = ReplaceZerosWithValue()
        transformed_ts = transformer.fit_transform(simple_timeseries_with_zeros)
        assert 1e-8 in transformed_ts["a"].values
        assert 1e-8 not in transformed_ts["b"].values
        assert 1e-8 in transformed_ts["c"].values

    def test_non_matching_attr_equals(self, simple_timeseries_with_zeros):
        transformer = ReplaceZerosWithValue()
        transformed_ts = transformer.fit_transform(simple_timeseries_with_zeros)
        assert 1e-8 in transformed_ts["a"].values
        assert 1e-8 not in transformed_ts["b"].values
        assert 1e-8 in transformed_ts["c"].values

    def test_keep_attrs(self, simple_timeseries_with_attrs):
        transformer = ReplaceZerosWithValue(items=["a", "b"])
        transformed_ts = transformer.fit_transform(simple_timeseries_with_attrs)
        assert transformed_ts.attrs == {
            "a": {"k_test": "value_1"},
            "b": {"k_test": "value_2"},
        }


class TestFFTHarmonics:
    def test_returns_timeseries(
        self,
        long_timeseries,
        arbitrary_periodic_series,
    ):
        long_timeseries.add_features(arbitrary_periodic_series)
        transformer = FFTHarmonics(items=["d"])
        transformed_ts = transformer.fit_transform(long_timeseries)
        assert isinstance(transformed_ts, Timeseries)

    def test_transformation(
        self,
        long_timeseries,
        arbitrary_periodic_series,
    ):
        long_timeseries.add_features(arbitrary_periodic_series)
        transformer = FFTHarmonics(items=["d"], peak_distance=1)
        transformed_ts = transformer.fit_transform(long_timeseries)

        assert "d_cos1" in transformed_ts.names
        assert "d_cos2" in transformed_ts.names
        assert "d" not in transformed_ts.names


class TestIncludeTemporalDifference:
    def test_returns_timeseries(self, simple_timeseries):
        transformer = IncludeTemporalDifference()
        transformed_ts = transformer.fit_transform(simple_timeseries)
        assert isinstance(transformed_ts, Timeseries)

    def test_fit(self):
        transformer = IncludeTemporalDifference()
        transformer.fit()
        assert transformer._is_fitted

    def test_transformation(self, timeseries_of_integers):
        transformer = IncludeTemporalDifference(items="a", order=1)
        transformed_ts = transformer.fit_transform(timeseries_of_integers)
        assert "d_a" in transformed_ts.names
        assert all(transformed_ts["d_a"].values == np.array([1, 3, -4, 0, 2]))


class TestCrossCorrelatedFeatures:
    def test_returns_timeseries(
        self, simple_timeseries, initialized_cross_correlated_features_transformer
    ):
        ts_T = initialized_cross_correlated_features_transformer.fit_transform(
            simple_timeseries
        )
        assert isinstance(ts_T, Timeseries)


class TestDecomposeDirections:
    def test_returns_timeseries(
        self, simple_timeseries, initialized_decompose_directions_transformer
    ):
        ts_T = initialized_decompose_directions_transformer.fit_transform(
            simple_timeseries
        )
        assert isinstance(ts_T, Timeseries)

    def test_transformation(
        self, simple_timeseries, initialized_decompose_directions_transformer
    ):
        ts_T = initialized_decompose_directions_transformer.fit_transform(
            simple_timeseries
        )
        assert "a" not in ts_T.names
        assert "a_X" in ts_T.names
        assert "a_Y" in ts_T.names

    def test_keep_attributes(
        self, simple_timeseries_with_attrs, initialized_decompose_directions_transformer
    ):
        transformed_ts = initialized_decompose_directions_transformer.fit_transform(
            simple_timeseries_with_attrs
        )
        assert transformed_ts.attrs == {
            "a_X": {"k_test": "value_1", "units": None, "eumUnit": None},
            "a_Y": {"k_test": "value_1", "units": None, "eumUnit": None},
            "b": {"k_test": "value_2"},
        }


class TestOtherTransforms:
    def test_AssertNames(self, simple_timeseries):
        trans = AssertNames(feature_names=["a", "b", "c"], target_names=["z"])
        ts_T = trans.fit_transform(simple_timeseries)

        assert isinstance(ts_T, Timeseries)

        with pytest.raises(Exception):
            trans = AssertNames(
                feature_names=["this", "should", "fail"], target_names=["z"]
            )
            ts_T = trans.fit_transform(simple_timeseries)

            assert isinstance(ts_T, Timeseries)

    def test_TimeAsFeature(self, simple_timeseries):
        trans = TimeAsFeature(period="356d")
        ts_T = trans.fit_transform(simple_timeseries)

        assert isinstance(ts_T, Timeseries)
        assert "time_cos_356d" in ts_T.names
        assert "time_sin_356d" in ts_T.names

    def test_Resample(self, simple_timeseries):
        trans = Resample(resample_freq="1d")
        ts_T = trans.fit_transform(simple_timeseries)
        assert isinstance(ts_T, Timeseries)
        assert ts_T.freq == "D"

    def test_FillMissing(self, simple_timeseries_with_nans):
        trans = FillMissing()
        ts_T = trans.fit_transform(simple_timeseries_with_nans)

        assert isinstance(ts_T, Timeseries)
        assert np.isnan(ts_T.values).sum() == 0

    def test_DropNaN(self, simple_timeseries_with_nans):
        trans = DropNaN()
        ts_T = trans.fit_transform(simple_timeseries_with_nans)

        assert isinstance(ts_T, Timeseries)
        assert np.isnan(ts_T.values).sum() == 0
        assert not ts_T.report.time.is_equidistant

    def test_DropVars(self, simple_timeseries_with_nans):
        trans = DropVars(items="b")
        ts_T = trans.fit_transform(simple_timeseries_with_nans)

        assert isinstance(ts_T, Timeseries)
        assert "a" in ts_T.names
        assert "b" not in ts_T.names

        trans = DropVars(attr_equals={"k_test": "value_1"})
        ts_T = trans.fit_transform(simple_timeseries_with_nans)

        assert isinstance(ts_T, Timeseries)
        assert "a" not in ts_T.names
        assert "b" in ts_T.names

    def test_IncludeLaggedFeatures(self, simple_timeseries):
        trans = IncludeLaggedFeatures(lags=[1, 2, 3], items=["a", "z"])
        ts_T = trans.fit_transform(simple_timeseries)

        assert isinstance(ts_T, Timeseries)
        assert ts_T.shape == (10, 10)
        assert np.all(ts_T["a_T3"].values[:-3] == simple_timeseries["a"].values[3:])


class TestMinMaxScaler:
    def test_returns_timeseries(self, simple_timeseries):
        scaler = MinMaxScaler()
        transformed_ts = scaler.fit_transform(simple_timeseries)
        ts = scaler.inverse_transform(transformed_ts)

        assert isinstance(transformed_ts, Timeseries)
        assert isinstance(ts, Timeseries)
        assert set(transformed_ts.names) == set(simple_timeseries.names)
        assert ts == simple_timeseries

    def test_transformation(self, timeseries_of_integers):
        scaler = MinMaxScaler()
        transformed_ts = scaler.fit_transform(timeseries_of_integers)
        np.testing.assert_almost_equal(transformed_ts["a"].values[2], 1)
        np.testing.assert_almost_equal(transformed_ts["a"].values[0], 0)
        np.testing.assert_almost_equal(transformed_ts["a"].values[3], 0)
        np.testing.assert_almost_equal(transformed_ts["c"].values[0], 1)
        np.testing.assert_almost_equal(transformed_ts["c"].values[-1], 0)


class TestScalers:
    @pytest.mark.parametrize(
        "trans",
        [
            StandardScaler(),
            MinMaxScaler(),
            RobustScaler(),
            MaxAbsScaler(),
            QuantileTransformer(),
            PowerTransformer(),
        ],
    )
    def test_fit_transform(self, trans, simple_timeseries):
        ts_T = trans.fit_transform(simple_timeseries)
        ts_iT = trans.inverse_transform(ts_T)

        assert simple_timeseries == ts_iT

    @pytest.mark.parametrize(
        "trans",
        [
            StandardScaler(),
            MinMaxScaler(),
            RobustScaler(),
            MaxAbsScaler(),
            QuantileTransformer(),
            PowerTransformer(),
        ],
    )
    def test_write_read(self, tmpdir, trans, simple_timeseries):
        filepath = tmpdir.mkdir("sub").join("test_write_read.zip")
        trans.fit(simple_timeseries)

        trans.write(filepath)
        trans_mem = transforms.read(filepath)

        ts_T = trans.transform(simple_timeseries)
        ts_T_mem = trans_mem.transform(simple_timeseries)

        assert np.allclose(ts_T.values, ts_T_mem.values)


class TestScalerApplyToAll:
    """Tests for the apply_to_all parameter in scalers.

    When apply_to_all=False (default): Each item gets its own independent scaler.
    When apply_to_all=True: A single scaler is fitted on all items together.
    """

    @pytest.mark.parametrize(
        "scaler_class",
        [
            StandardScaler,
            MinMaxScaler,
            RobustScaler,
            MaxAbsScaler,
        ],
    )
    def test_apply_to_all_false_creates_per_item_scalers(
        self, scaler_class, simple_timeseries
    ):
        """When apply_to_all=False, each item should have its own scaler."""
        scaler = scaler_class()
        scaler.fit_transform(simple_timeseries, apply_to_all=False)

        assert scaler._apply_to_all is False
        assert isinstance(scaler.item_method, dict)
        assert set(scaler.item_method.keys()) == set(simple_timeseries.names)

    @pytest.mark.parametrize(
        "scaler_class",
        [
            StandardScaler,
            MinMaxScaler,
            RobustScaler,
            MaxAbsScaler,
        ],
    )
    def test_apply_to_all_true_creates_single_scaler(
        self, scaler_class, simple_timeseries
    ):
        """When apply_to_all=True, a single scaler should be used for all items."""
        scaler = scaler_class()
        scaler.fit_transform(simple_timeseries, apply_to_all=True)

        assert scaler._apply_to_all is True
        assert not isinstance(scaler.item_method, dict)

    @pytest.mark.parametrize(
        "scaler_class",
        [
            StandardScaler,
            MinMaxScaler,
            RobustScaler,
            MaxAbsScaler,
        ],
    )
    def test_apply_to_all_inverse_transform_roundtrip(
        self, scaler_class, simple_timeseries
    ):
        """Inverse transform should recover original data for both apply_to_all modes."""
        # Test with apply_to_all=False
        scaler_false = scaler_class()
        ts_T_false = scaler_false.fit_transform(simple_timeseries, apply_to_all=False)
        ts_iT_false = scaler_false.inverse_transform(ts_T_false)
        assert simple_timeseries == ts_iT_false

        # Test with apply_to_all=True
        scaler_true = scaler_class()
        ts_T_true = scaler_true.fit_transform(simple_timeseries, apply_to_all=True)
        ts_iT_true = scaler_true.inverse_transform(ts_T_true)
        assert simple_timeseries == ts_iT_true

    def test_apply_to_all_default_is_false(self, simple_timeseries):
        """Default behavior should be apply_to_all=False."""
        scaler = StandardScaler()
        scaler.fit_transform(simple_timeseries)

        assert scaler._apply_to_all is False
        assert isinstance(scaler.item_method, dict)

    def test_apply_to_all_via_fit_method(self, simple_timeseries):
        """apply_to_all should work when passed to fit() directly."""
        scaler = StandardScaler()
        scaler.fit(simple_timeseries, apply_to_all=True)

        assert scaler._apply_to_all is True
        assert not isinstance(scaler.item_method, dict)

    def test_apply_to_all_true_uses_unified_scaler_state(self):
        """apply_to_all=True uses a single sklearn scaler with multi-column state."""
        import pandas as pd

        features_df = pd.DataFrame(
            {
                "a": [1, 2, 3, 4, 5],
                "b": [100, 150, 200, 400, 500],
            },
            index=pd.date_range("2020-01-01", periods=5, freq="h"),
        )
        targets_df = pd.DataFrame(
            {"target": [10, 20, 30, 40, 50]},
            index=pd.date_range("2020-01-01", periods=5, freq="h"),
        )
        ts = Timeseries(features=features_df, targets=targets_df)

        # With apply_to_all=True, the scaler stores state for multiple columns
        scaler = MinMaxScaler()
        scaler.fit_transform(ts.features, apply_to_all=True)

        # Check that the underlying sklearn scaler has feature-wise min/max
        # (not stored as separate per-item scalers)
        assert hasattr(scaler.item_method, "data_min_")
        assert hasattr(scaler.item_method, "data_max_")
        assert len(scaler.item_method.data_min_) == 2  # Two features
        assert len(scaler.item_method.data_max_) == 2

    def test_apply_to_all_false_uses_separate_scaler_states(self):
        """apply_to_all=False uses separate sklearn scaler instances per item."""
        import pandas as pd

        features_df = pd.DataFrame(
            {
                "a": [1, 2, 3, 4, 5],
                "b": [100, 150, 200, 400, 500],
            },
            index=pd.date_range("2020-01-01", periods=5, freq="h"),
        )
        targets_df = pd.DataFrame(
            {"target": [10, 20, 30, 40, 50]},
            index=pd.date_range("2020-01-01", periods=5, freq="h"),
        )
        ts = Timeseries(features=features_df, targets=targets_df)

        # With apply_to_all=False, each item has its own scaler
        scaler = MinMaxScaler()
        scaler.fit_transform(ts.features, apply_to_all=False)

        # Each item's scaler only knows about its single feature
        assert "a" in scaler.item_method
        assert "b" in scaler.item_method
        assert len(scaler.item_method["a"].data_min_) == 1  # Single feature per scaler
        assert len(scaler.item_method["b"].data_min_) == 1
