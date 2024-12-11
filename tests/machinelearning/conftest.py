from pytest import fixture
from blue_ml.machinelearning.architectures.keras import BlueLSTM, BlueDense


@fixture
def ts_for_training(long_timeseries):
    return long_timeseries.split(0.8)[0]


@fixture
def ts_for_testing(long_timeseries):
    return long_timeseries.split(0.8)[1]


@fixture
def timesteps_width():
    return 3


@fixture
def lstm_model(timesteps_width):
    return BlueLSTM(timesteps_width=timesteps_width, units_per_layer=[64, 128])


@fixture
def fit_lstm_model(lstm_model, ts_for_training):
    lstm_model.fit(ts_for_training)
    return lstm_model


@fixture
def dense_nn_model():
    return BlueDense(units_per_layer=[64, 128])


@fixture
def fit_dense_nn_model(dense_nn_model, ts_for_training):
    dense_nn_model.fit(ts_for_training)
    return dense_nn_model
