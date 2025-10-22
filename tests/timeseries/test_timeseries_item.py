import pytest


def test_access_attrs(simple_timeseries_with_attrs):
    assert simple_timeseries_with_attrs["a"].attrs["k_test"] == "value_1"
    assert "k_test" in simple_timeseries_with_attrs["a"].attrs.keys()
    assert "k_test" in simple_timeseries_with_attrs.features["a"].attrs.keys()


def test_set_attrs_by_item(simple_timeseries, simple_attributes):
    simple_timeseries.set_item_attrs(simple_attributes)
    assert simple_timeseries["a"].attrs == {"k_test": "value_1"}
    assert simple_timeseries["b"].attrs == {"k_test": "value_2"}
    assert simple_timeseries["c"].attrs == {}
    assert simple_timeseries.features["a"].attrs == {"k_test": "value_1"}
    assert simple_timeseries.features["b"].attrs == {"k_test": "value_2"}
    assert simple_timeseries.features["c"].attrs == {}


@pytest.mark.skip(reason="We removed _ds from TimeseriesData")
def test_hidden_ds_attributes(simple_timeseries_with_attrs):
    assert "a" in simple_timeseries_with_attrs.attrs.keys()
    assert simple_timeseries_with_attrs.attrs["a"]["k_test"] == "value_1"

    assert "a" in simple_timeseries_with_attrs.features._ds.attrs.keys()
    assert "a" in simple_timeseries_with_attrs.features.attrs.keys()
    assert simple_timeseries_with_attrs.features.attrs["a"]["k_test"] == "value_1"

    assert simple_timeseries_with_attrs["a"]._ds.attrs["k_test"] == "value_1"
    assert simple_timeseries_with_attrs["a"].attrs["k_test"] == "value_1"


def test_data_inheritance(simple_timeseries_with_attrs):
    assert (
        simple_timeseries_with_attrs["a"] == simple_timeseries_with_attrs.features["a"]
    )
    assert (
        simple_timeseries_with_attrs["z"] == simple_timeseries_with_attrs.targets["z"]
    )
    assert simple_timeseries_with_attrs["a"].attrs == {"k_test": "value_1"}
    assert simple_timeseries_with_attrs.features["b"].attrs["k_test"] == "value_2"
    assert simple_timeseries_with_attrs["z"].attrs == {}
