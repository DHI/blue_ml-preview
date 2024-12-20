def test_set_attrs_by_item(simple_timeseries, simple_attributes):
    simple_timeseries.set_attrs_by_item(simple_attributes)
    assert simple_timeseries.features.attrs == {
        "a": {"k_test": "v_test"},
        "b": {},
        "c": {},
    }
    assert simple_timeseries.targets.attrs == {"z": {}}
