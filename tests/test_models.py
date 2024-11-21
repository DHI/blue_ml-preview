import pytest
import mikeio
import numpy as np
import pandas as pd
from blue_ml import Timeseries
from blue_ml.machinelearning.architectures.keras import BlueLSTM, BlueDense

# Generate dummy data
np.random.seed(0)


@pytest.fixture
def no_timesteps():
    return 100

@pytest.fixture
def nd_features(no_timesteps):
    features = np.random.randn(no_timesteps, 3)
    return features


@pytest.fixture
def nd_targets(no_timesteps):
    targets = np.random.rand(no_timesteps, 1)
    return targets


@pytest.fixture
def nd_all(nd_features, nd_targets):
    return np.concatenate([nd_features, nd_targets], axis=1)



@pytest.fixture
def nd_time(no_timesteps):
    reference_time = pd.date_range(start="1/1/2018", periods=no_timesteps, freq="D")
    return reference_time


@pytest.fixture
def feature_names():
    return ["a", "b", "c"]


@pytest.fixture
def target_names():
    return ["z"]


@pytest.fixture
def df_features(nd_features, nd_time, feature_names):
    return pd.DataFrame(nd_features, index=nd_time, columns=feature_names)


@pytest.fixture
def df_targets(nd_targets, nd_time, target_names):
    return pd.DataFrame(nd_targets, index=nd_time, columns=target_names)


@pytest.fixture
def ts_sample(df_features, df_targets):
    return Timeseries(
        features=df_features, targets=df_targets, attrs={"a": {"k_test": "v_test"}}
    )


@pytest.fixture
def arbitrary_vector(no_timesteps):
    return np.random.randn(no_timesteps)


@pytest.fixture
def arbitrary_timeseries(df_features, df_targets):
    return Timeseries(features=df_features, targets=df_targets)




class TestKerasLSTM:
    @pytest.fixture
    def timesteps_width(self):
        return 3
    
    @pytest.fixture
    def BlueLSTM(self, timesteps_width):
        return BlueLSTM(timesteps_width=timesteps_width,units_per_layer=[64,128])
    
    
    def test_fit_predict(self, BlueLSTM, arbitrary_timeseries, timesteps_width):

        ts_train, ts_test = arbitrary_timeseries.split(0.8)

        BlueLSTM.fit(ts_train)
        ts_pred = BlueLSTM.predict(ts_test)

        assert isinstance(ts_pred, Timeseries)
        assert ts_pred.targets.values.shape[0] == ts_test.targets.values.shape[0] - timesteps_width + 1
        assert ts_pred.targets.values.shape[1] == ts_test.targets.values.shape[1]
        assert ts_pred.targets.names == ts_test.targets.names 
        


class TestKerasDense:
    @pytest.fixture
    def timesteps_width(self):
        return 3
    
    @pytest.fixture
    def BlueLSTM(self, timesteps_width):
        return BlueDense(units_per_layer=[64,128])
    
    
    def test_fit_predict(self, BlueLSTM, arbitrary_timeseries, timesteps_width):

        ts_train, ts_test = arbitrary_timeseries.split(0.8)

        BlueLSTM.fit(ts_train)
        ts_pred = BlueLSTM.predict(ts_test)

        assert isinstance(ts_pred, Timeseries)
        assert ts_pred.targets.values.shape == ts_test.targets.values.shape
        assert ts_pred.targets.names == ts_test.targets.names   

