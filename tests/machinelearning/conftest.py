import numpy as np
import pandas as pd
from pytest import fixture
from blue_ml import Timeseries


@fixture(scope="session")
def session_long_timeseries():
    """Create a session-scoped timeseries for ML tests to avoid recreating data."""
    np.random.seed(42)
    n_timesteps = 100
    time_index = pd.date_range("2020-01-01", periods=n_timesteps, freq="h")

    # Create random data
    features = pd.DataFrame(
        np.random.randn(n_timesteps, 3),
        index=time_index,
        columns=["feature_0", "feature_1", "feature_2"],
    )
    targets = pd.DataFrame(
        np.random.randn(n_timesteps, 1), index=time_index, columns=["target_0"]
    )

    return Timeseries(features=features, targets=targets)


@fixture(scope="session")
def tstep_width():
    return 3


@fixture(scope="session")
def units_by_layer():
    return [12, 24]


@fixture(scope="session")
def fit_lstm_model(session_long_timeseries, tstep_width, units_by_layer):
    from blue_ml.machinelearning.architectures.keras import BlueLSTM

    lstm_model = BlueLSTM(timesteps_width=tstep_width, units_per_layer=units_by_layer)
    lstm_model.fit(session_long_timeseries, epochs=4, auto_split=True)
    return lstm_model


@fixture
def initialized_dense_nn(units_by_layer):
    from blue_ml.machinelearning.architectures.keras import BlueDense

    return BlueDense(units_per_layer=units_by_layer, auto_split=True)


@fixture(scope="session")
def fit_dense_nn_model(session_long_timeseries, units_by_layer):
    from blue_ml.machinelearning.architectures.keras import BlueDense

    # TODO: fix and test initialization with chain: it overwrite _train_pct and others
    # dense_nn_model = BlueDense.start_multi().add_multi(12).add_multi(24)
    dense_nn_model = BlueDense(units_per_layer=units_by_layer)
    dense_nn_model.fit(session_long_timeseries, epochs=4, auto_split=True)
    return dense_nn_model


@fixture
def fit_ridge_model(long_timeseries_32bit):
    from blue_ml.machinelearning.architectures.regression import BlueRidge

    ridge_model = BlueRidge()
    ridge_model.fit(long_timeseries_32bit, auto_split=True)
    return ridge_model


@fixture
def fit_linear_model(long_timeseries_32bit):
    from blue_ml.machinelearning.architectures.regression import BlueLinearModel

    linear_model = BlueLinearModel()
    linear_model.fit(long_timeseries_32bit, auto_split=True)
    return linear_model


@fixture
def fit_gboost_model(long_timeseries_32bit):
    from blue_ml.machinelearning.architectures.regression import BlueGBoost

    gboost_model = BlueGBoost()
    gboost_model.fit(long_timeseries_32bit, auto_split=True)
    return gboost_model
