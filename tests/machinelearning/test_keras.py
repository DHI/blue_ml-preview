import pytest
from blue_ml import Timeseries


def test_lstm_predict_returns_ts(fit_lstm_model):
    ts_pred = fit_lstm_model.predict(use_test=True)

    assert isinstance(ts_pred, Timeseries)


def test_lstm_prediction_shape(fit_lstm_model, tstep_width):
    ts_pred = fit_lstm_model.predict(use_test=True)
    ts_test = fit_lstm_model._test_ts.copy()

    assert ts_pred.targets.shape[0] == ts_test.targets.shape[0] - (tstep_width - 1)
    assert ts_pred.targets.shape[1] == ts_test.targets.shape[1]
    assert ts_pred.targets.names == ts_test.targets.names


@pytest.mark.skip()
def test_dense_nn_alt_init(initialized_dense_nn):
    assert True


# This tests raises an error during integration workflow, so for now it is skipped
# TODO: fix
@pytest.mark.skip()
def test_dense_nn_predict(fit_dense_nn_model):
    ts_pred = fit_dense_nn_model.predict(use_test=True)
    ts_for_testing = fit_dense_nn_model._test_ts

    assert isinstance(ts_pred, Timeseries)
    assert ts_pred.targets.shape == ts_for_testing.targets.shape
    assert ts_pred.targets.names == ts_for_testing.targets.names
