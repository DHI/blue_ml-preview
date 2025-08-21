import numpy as np
from blue_ml.timeseries import pipeline


def test_pipeline_with_two_transforms(
    timeseries_of_integers_with_zeros, pipeline_with_two_transforms
):
    pipeline_with_two_transforms.fit(timeseries_of_integers_with_zeros)
    ts = pipeline_with_two_transforms.transform(timeseries_of_integers_with_zeros)

    assert np.allclose(ts["b"].values, np.array([3, 1, -999, 1, 5, 1]))
    assert np.allclose(ts["c"].values, np.array([-999, -999, 2, 1, 3, 1]))

    assert "a_X" in ts.features.names
    assert "a_Y" in ts.features.names
    assert "a" not in ts.features.names


def test_pipeline_order(pipeline_modifying_attrs, simple_timeseries_with_units):
    ts = pipeline_modifying_attrs.fit_transform(simple_timeseries_with_units)

    assert ts.attrs == {
        "a": {"units": "neg_u"},
        "b": {"units": "neg_u"},
        "c": {"units": "u"},
    }
    assert np.allclose(ts["a"].values, np.array([-1, -2, -5, -1, -1, -3]))
    assert np.allclose(ts["b"].values, np.array([-3, -1, -2, -1, -5, -1]))
    assert np.allclose(ts["c"].values, np.array([6, 4, 1, 0, 2, 0]))


def test_pipeline_order_inverted(
    pipeline_modifying_attrs_inverted, simple_timeseries_with_units
):
    ts = pipeline_modifying_attrs_inverted.fit_transform(simple_timeseries_with_units)

    assert ts.attrs == {
        "a": {"units": "neg_u"},
        "b": {"units": "neg_u"},
        "c": {"units": "u"},
    }
    assert np.allclose(ts["a"].values, np.array([0, -1, -4, 0, 0, -2]))
    assert np.allclose(ts["b"].values, np.array([-2, 0, -1, 0, -4, 0]))
    assert np.allclose(ts["c"].values, np.array([6, 4, 1, 0, 2, 0]))


def test_scaler_pipeline_has_inverse_transform(
    pipeline_of_multiple_scalers, timeseries_of_integers
):
    pipeline_of_multiple_scalers.fit(timeseries_of_integers)
    transformed_ts = pipeline_of_multiple_scalers.transform(timeseries_of_integers)
    ts = pipeline_of_multiple_scalers.inverse_transform(transformed_ts)

    assert np.allclose(ts["a"].values, timeseries_of_integers["a"].values)
    assert np.allclose(ts["b"].values, timeseries_of_integers["b"].values)


def test_write_read(tmpdir, pipeline_of_multiple_scalers, timeseries_of_integers):
    filepath = tmpdir.mkdir("sub").join("test_write_read.zip")

    pipeline_of_multiple_scalers.fit(timeseries_of_integers)
    pipeline_of_multiple_scalers.write(filepath)
    pipeline_from_memory = pipeline.read(filepath)

    transformed_ts = pipeline_of_multiple_scalers.transform(timeseries_of_integers)
    transformed_ts_mem = pipeline_from_memory.transform(timeseries_of_integers)

    assert len(pipeline_of_multiple_scalers.steps) == len(pipeline_from_memory.steps)

    assert np.allclose(transformed_ts_mem["a"].values, transformed_ts["a"].values)
