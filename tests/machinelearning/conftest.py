from pytest import fixture
from blue_ml.machinelearning.architectures.keras import BlueLSTM, BlueDense


@fixture
def fit_lstm_model(long_timeseries):
    lstm_model = BlueLSTM(timesteps_width=3, units_per_layer=[12, 24])
    lstm_model.fit(long_timeseries)
    return lstm_model


@fixture
def fit_dense_nn_model(long_timeseries):
    dense_nn_model = BlueDense(units_per_layer=[12, 24])
    dense_nn_model.fit(long_timeseries)
    return dense_nn_model
