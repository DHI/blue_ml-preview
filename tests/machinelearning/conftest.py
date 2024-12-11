from pytest import fixture
from blue_ml.machinelearning.architectures.keras import BlueLSTM, BlueDense


@fixture
def ts_for_training(long_timeseries):
    return long_timeseries.split(0.8)[0]


@fixture
def ts_for_testing(long_timeseries):
    return long_timeseries.split(0.8)[1]


@fixture
def fit_lstm_model(ts_for_training):
    lstm_model = BlueLSTM(timesteps_width=3, units_per_layer=[12, 24])
    lstm_model.fit(ts_for_training)
    return lstm_model


@fixture
def fit_dense_nn_model(ts_for_training):
    dense_nn_model = BlueDense(units_per_layer=[12, 24], tree=["N", "N", "N"])
    dense_nn_model.fit(ts_for_training)
    return dense_nn_model
