import pytest

from blue_ml.timeseries.timeseries_data import TimeseriesData, ItemClass


def test_set_attrs_by_item(simple_timeseries, simple_attributes):
    simple_timeseries.set_attrs_by_item(simple_attributes)
    assert simple_timeseries.attrs == {
        "a": {"k_test": "value_1"},
        "b": {"k_test": "value_2"},
        "c": {},
        "z": {},
    }
    assert simple_timeseries.features.attrs == {
        "a": {"k_test": "value_1"},
        "b": {"k_test": "value_2"},
        "c": {},
    }
    assert simple_timeseries.targets.attrs == {"z": {}}


@pytest.mark.parametrize("item_class", [ItemClass.FEATURE, ItemClass.TARGET])
def test_eq(simple_timeseries, simple_df, item_class):
    ts_data = TimeseriesData(simple_df, item_class=item_class)
    assert simple_timeseries.features == ts_data
