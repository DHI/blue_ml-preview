from pytest import fixture
from blue_ml.machinelearning.architectures.keras import BlueLSTM, BlueDense
from blue_ml.machinelearning.architectures.regression import (
    BlueGBoost,
    BlueLinearModel,
    BlueRidge,
)


# @fixture
# def ts_for_training(long_timeseries):
#     return long_timeseries.split(0.8)[0]


# @fixture
# def ts_for_testing(long_timeseries):
#     return long_timeseries.split(0.8)[1]


# @fixture
# def ts32bit_for_training(long_timeseries_32bit):
#     return long_timeseries_32bit.split(0.8)[0]


# @fixture
# def ts32bit_for_testing(long_timeseries_32bit):
#     return long_timeseries_32bit.split(0.8)[1]


@fixture
def fit_lstm_model(long_timeseries):
    lstm_model = BlueLSTM(timesteps_width=3, units_per_layer=[12, 24])
    lstm_model.fit(long_timeseries)
    return lstm_model


@fixture
def fit_dense_nn_model(long_timeseries):
    dense_nn_model = BlueDense.start_multi().add_multi(12).add_multi(24)
    dense_nn_model.fit(long_timeseries)
    return dense_nn_model


@fixture
def fit_ridge_model(long_timeseries_32bit):
    ridge_model = BlueRidge()
    ridge_model.fit(long_timeseries_32bit)
    return ridge_model


@fixture
def fit_linear_model(long_timeseries_32bit):
    linear_model = BlueLinearModel()
    linear_model.fit(long_timeseries_32bit)
    return linear_model


@fixture
def fit_gboost_model(long_timeseries_32bit):
    gboost_model = BlueGBoost()
    gboost_model.fit(long_timeseries_32bit)
    return gboost_model
