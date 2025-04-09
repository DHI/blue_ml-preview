import pytest
from blue_ml import Timeseries


def test_lstm_predict(fit_lstm_model, ts_for_testing):
    ts_pred = fit_lstm_model.predict(ts_for_testing)

    timesteps_width = 3

    assert isinstance(ts_pred, Timeseries)
    assert (
        ts_pred.targets.values.shape[0]
        == ts_for_testing.targets.values.shape[0] - timesteps_width + 1
    )
    assert ts_pred.targets.values.shape[1] == ts_for_testing.targets.values.shape[1]
    assert ts_pred.targets.names == ts_for_testing.targets.names


# This tests raises an error during integration workflow, so for now it is skipped
# TODO: fix
# @pytest.mark.skip
def test_dense_nn_predict(fit_dense_nn_model, ts_for_testing):
    ts_pred = fit_dense_nn_model.predict(ts_for_testing)

    assert isinstance(ts_pred, Timeseries)
    assert ts_pred.targets.values.shape == ts_for_testing.targets.values.shape
    assert ts_pred.targets.names == ts_for_testing.targets.names
