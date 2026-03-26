import pytest

from blue_ml.timeseries.operations import TimeseriesSelector
from blue_ml.timeseries.factories import TimeseriesFactory


def test_sel_returns_expected_time_subset(timeseries_of_integers):
    ts = timeseries_of_integers
    selected_time = ts.time[:2]

    result = TimeseriesSelector.sel(ts, time=selected_time)

    assert list(result.time.values) == list(selected_time.values)
    assert result.features.names == ts.features.names
    assert result.targets.names == ts.targets.names


def test_isel_returns_expected_positional_subset(timeseries_of_integers):
    ts = timeseries_of_integers

    result = TimeseriesSelector.isel(ts, time=[0, 2, 4])

    assert len(result.time) == 3
    assert list(result.time.values) == list(ts.time.values[[0, 2, 4]])
    assert result.features.names == ts.features.names
    assert result.targets.names == ts.targets.names


def test_sel_preserves_empty_targets(simple_df):
    ts = TimeseriesFactory.for_prediction(features=simple_df)
    selected_time = ts.time[:3]

    result = TimeseriesSelector.sel(ts, time=selected_time)

    assert list(result.time.values) == list(selected_time.values)
    assert result.has_targets is False
    assert result.n_targets == 0
    assert result.features.names == ts.features.names


def test_isel_preserves_empty_targets(simple_df):
    ts = TimeseriesFactory.for_prediction(features=simple_df)

    result = TimeseriesSelector.isel(ts, time=slice(1, 5))

    assert len(result.time) == 4
    assert list(result.time.values) == list(ts.time.values[1:5])
    assert result.has_targets is False
    assert result.n_targets == 0


def test_sel_from_attrs_selects_matching_feature(simple_timeseries_with_attrs):
    result = TimeseriesSelector.sel_from_attrs(
        simple_timeseries_with_attrs, k_test="value_2"
    )

    assert result.features.names == ["b"]
    assert result.n_targets == 0


def test_get_item_names_from_attrs_returns_matching_items(simple_timeseries_with_attrs):
    names = TimeseriesSelector.get_item_names_from_attrs(
        simple_timeseries_with_attrs, k_test="value_2"
    )

    assert names == ["b"]


def test_sel_from_attrs_can_select_target(simple_timeseries_with_attrs):
    ts = simple_timeseries_with_attrs.copy()
    ts.set_item_attrs({"z": {"k_test": "target_value"}})

    result = TimeseriesSelector.sel_from_attrs(ts, k_test="target_value")

    assert result.n_features == 0
    assert result.targets.names == ["z"]
