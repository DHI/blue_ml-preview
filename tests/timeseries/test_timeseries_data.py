import pytest
import xarray as xr

from blue_ml.timeseries.timeseries_data import TimeseriesData, ItemClass


def test_set_attrs_by_item(simple_timeseries, simple_attributes):
    simple_timeseries.set_item_attrs(simple_attributes)
    assert simple_timeseries.attrs == {
        "a": {"k_test": "value_1"},
        "b": {"k_test": "value_2"},
    }
    assert simple_timeseries.features.attrs == {
        "a": {"k_test": "value_1"},
        "b": {"k_test": "value_2"},
    }
    assert simple_timeseries.targets.attrs == {}


@pytest.mark.parametrize("item_class", [ItemClass.FEATURE, ItemClass.TARGET])
def test_eq(simple_timeseries, simple_df, item_class):
    ts_data = TimeseriesData(simple_df, item_class=item_class)
    assert simple_timeseries.features == ts_data


@pytest.mark.parametrize("item_class", [ItemClass.FEATURE, ItemClass.TARGET])
def test_init_with_empty_dataset_without_time_coord(item_class):
    ts_data = TimeseriesData(xr.Dataset(), item_class=item_class)

    ds = ts_data.as_xarray()
    assert len(ds.data_vars) == 0
    assert "time" in ds.coords
    assert len(ds.time) == 0


@pytest.mark.parametrize("item_class", [ItemClass.FEATURE, ItemClass.TARGET])
def test_init_with_empty_dataarray_without_time_coord(item_class):
    ts_data = TimeseriesData(xr.DataArray([], dims=["index"]), item_class=item_class)

    ds = ts_data.as_xarray()
    assert len(ds.data_vars) == 0
    assert "time" in ds.coords
    assert len(ds.time) == 0
