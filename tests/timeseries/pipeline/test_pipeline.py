import numpy as np


def test_pipeline_with_two_transforms(
    timeseries_of_integers_with_zeros, pipeline_with_two_transforms
):
    pipeline_with_two_transforms.fit(timeseries_of_integers_with_zeros)
    ts = pipeline_with_two_transforms.transform(timeseries_of_integers_with_zeros)

    assert all(ts["b"].values == np.array([3, 1, -999, 1, 5, 1]))
    assert all(ts["c"].values == np.array([-999, -999, 2, 1, 3, 1]))

    assert "a_X" in ts.features.names
    assert "a_Y" in ts.features.names
    assert "a" not in ts.features.names
