import numpy as np


def test_pipeline_with_two_transforms(
    timeseries_of_integers_with_zeros, pipeline_with_two_transforms
):
    pipeline_with_two_transforms.fit(timeseries_of_integers_with_zeros)
    ts = pipeline_with_two_transforms.transform(timeseries_of_integers_with_zeros)

    assert all(ts["b @ s1"].values == np.array([3, 1, -999, 1, 5, 1]))
    assert all(ts["c @ s1"].values == np.array([-999, -999, 2, 1, 3, 1]))

    assert "a_X @ s1" in ts.features.names
    assert "a_Y @ s1" in ts.features.names
    assert "a @ s1" not in ts.features.names
