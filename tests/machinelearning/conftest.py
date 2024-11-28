import numpy as np
import pandas as pd

from pytest import fixture

from blue_ml import Timeseries
from blue_ml.machinelearning.architectures.keras import BlueLSTM, BlueDense


# Generate dummy data
np.random.seed(0)


@fixture
def no_timesteps():
    return 100


@fixture
def nd_features(no_timesteps):
    features = np.random.randn(no_timesteps, 3)
    return features


@fixture
def nd_targets(no_timesteps):
    targets = np.random.rand(no_timesteps, 1)
    return targets


@fixture
def nd_all(nd_features, nd_targets):
    return np.concatenate([nd_features, nd_targets], axis=1)


@fixture
def nd_time(no_timesteps):
    reference_time = pd.date_range(start="1/1/2018", periods=no_timesteps, freq="D")
    return reference_time


@fixture
def feature_names():
    return ["a", "b", "c"]


@fixture
def target_names():
    return ["z"]


@fixture
def df_features(nd_features, nd_time, feature_names):
    return pd.DataFrame(nd_features, index=nd_time, columns=feature_names)


@fixture
def df_targets(nd_targets, nd_time, target_names):
    return pd.DataFrame(nd_targets, index=nd_time, columns=target_names)


@fixture
def ts_sample(df_features, df_targets):
    return Timeseries(features=df_features, targets=df_targets, attrs={"a": {"k_test": "v_test"}})


@fixture
def arbitrary_vector(no_timesteps):
    return np.random.randn(no_timesteps)


@fixture
def arbitrary_timeseries(df_features, df_targets):
    return Timeseries(features=df_features, targets=df_targets)


@fixture
def train_ts(arbitrary_timeseries):
    return arbitrary_timeseries.split(0.8)[0]


@fixture
def test_ts(arbitrary_timeseries):
    return arbitrary_timeseries.split(0.8)[1]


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
