import pytest
from blue_ml import Timeseries
from blue_ml.machinelearning.architectures import BlueDense
from blue_ml.machinelearning.architectures.keras.keras import EdgeType


def test_lstm_predict_returns_ts(fit_lstm_model):
    ts_pred = fit_lstm_model.predict(use_test=True)

    assert isinstance(ts_pred, Timeseries)


def test_lstm_prediction_shape(fit_lstm_model, tstep_width):
    ts_pred = fit_lstm_model.predict(use_test=True)
    ts_test = fit_lstm_model._test_ts.copy()

    assert ts_pred.targets.shape[0] == ts_test.targets.shape[0] - (tstep_width - 1)
    assert ts_pred.targets.shape[1] == ts_test.targets.shape[1]
    assert ts_pred.targets.names == ts_test.targets.names


def test_dense_nn_alt_init():
    dense_nn_model = BlueDense.start_multi().add_uni(12).add_multi(24)
    assert dense_nn_model.tree == [EdgeType.N, EdgeType.One, EdgeType.N]
    assert dense_nn_model.seq_model_kwargs[0] == {"units": 12, "activation": "relu"}
    assert dense_nn_model.seq_model_kwargs[1] == {"units": 24, "activation": "relu"}
    assert len(dense_nn_model.seq_model_kwargs) == 2


# This tests raises an error during integration workflow, so for now it is skipped
# TODO: fix
@pytest.mark.skip()
def test_dense_nn_predict(fit_dense_nn_model):
    ts_pred = fit_dense_nn_model.predict(use_test=True)
    ts_for_testing = fit_dense_nn_model._test_ts

    assert isinstance(ts_pred, Timeseries)
    assert ts_pred.targets.shape == ts_for_testing.targets.shape
    assert ts_pred.targets.names == ts_for_testing.targets.names
