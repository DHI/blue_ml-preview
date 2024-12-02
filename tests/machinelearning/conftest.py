from pytest import fixture
from blue_ml.machinelearning.architectures.keras import BlueLSTM, BlueDense


@fixture
def train_ts(long_timeseries):
    return long_timeseries.split(0.8)[0]


@fixture
def test_ts(long_timeseries):
    return long_timeseries.split(0.8)[1]


@fixture
def timesteps_width():
    return 3


@fixture
def lstm_model(timesteps_width):
    return BlueLSTM(timesteps_width=timesteps_width, units_per_layer=[64, 128])


@fixture
def fit_lstm_model(lstm_model, train_ts):
    lstm_model.fit(train_ts)
    return lstm_model


@fixture
def dense_nn_model():
    return BlueDense(units_per_layer=[64, 128])


@fixture
def fit_dense_nn_model(dense_nn_model, train_ts):
    dense_nn_model.fit(train_ts)
    return dense_nn_model
