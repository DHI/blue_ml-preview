import pytest
import numpy as np
import pandas as pd
from blue_ml import Timeseries
from blue_ml.machinelearning.architectures.keras.keras import (
    EdgeType,
    _process_kwargs,
    parse_edge_type,
)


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
    from blue_ml.machinelearning.architectures import BlueDense

    dense_nn_model = BlueDense().add_single(12).add_multi(24)
    assert dense_nn_model.tree == ["One", "N"]
    assert dense_nn_model.seq_model_kwargs[0] == {"units": 12, "activation": "relu"}
    assert dense_nn_model.seq_model_kwargs[1] == {"units": 24, "activation": "relu"}
    assert len(dense_nn_model.seq_model_kwargs) == 2


def test_dense_compile_uses_model_output_names():
    from blue_ml.machinelearning.architectures import BlueDense

    n_timesteps = 24
    time_index = pd.date_range("2020-01-01", periods=n_timesteps, freq="h")
    features = pd.DataFrame(
        np.random.randn(n_timesteps, 3),
        index=time_index,
        columns=["feature_0", "feature_1", "feature_2"],
    )
    targets = pd.DataFrame(
        np.random.randn(n_timesteps, 2),
        index=time_index,
        columns=["target_0", "target_1"],
    )
    ts = Timeseries(features=features, targets=targets)

    model = BlueDense(units_per_layer=[8])
    model.fit(ts, epochs=1)

    assert model.output_names == model.model.output_names


def test_lstm_multi_output_fit_predict_structure():
    from blue_ml.machinelearning.architectures import BlueLSTM

    n_timesteps = 32
    time_index = pd.date_range("2020-01-01", periods=n_timesteps, freq="h")
    features = pd.DataFrame(
        np.random.randn(n_timesteps, 4),
        index=time_index,
        columns=["feature_0", "feature_1", "feature_2", "feature_3"],
    )
    targets = pd.DataFrame(
        np.random.randn(n_timesteps, 2),
        index=time_index,
        columns=["target_0", "target_1"],
    )
    ts = Timeseries(features=features, targets=targets)

    model = BlueLSTM(timesteps_width=4, units_per_layer=[8])
    model.fit(ts, epochs=1, auto_split=True)
    ts_pred = model.predict(use_test=True)

    assert isinstance(ts_pred, Timeseries)
    assert ts_pred.targets.shape[1] == 2
    assert ts_pred.targets.names == ts.targets.names


def test_lstm_deprecated_start_helpers_return_instance():
    from blue_ml.machinelearning.architectures import BlueLSTM

    with pytest.deprecated_call():
        model_multi = BlueLSTM.start_multi()
    with pytest.deprecated_call():
        model_uni = BlueLSTM.start_uni()

    assert isinstance(model_multi, BlueLSTM)
    assert isinstance(model_uni, BlueLSTM)


def test_dense_deprecated_start_helpers_return_instance():
    from blue_ml.machinelearning.architectures import BlueDense

    with pytest.deprecated_call():
        model_multi = BlueDense.start_multi()
    with pytest.deprecated_call():
        model_uni = BlueDense.start_uni()

    assert isinstance(model_multi, BlueDense)
    assert isinstance(model_uni, BlueDense)


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (1, EdgeType.One),
        ("1", EdgeType.One),
        ("one", EdgeType.One),
        ("One", EdgeType.One),
        ("n", EdgeType.N),
        ("N", EdgeType.N),
        (EdgeType.N, EdgeType.N),
        (EdgeType.One, EdgeType.One),
    ],
)
def test_parse_edge_type_supported_values(value, expected):
    assert parse_edge_type(value) == expected


def test_parse_edge_type_invalid_value_raises():
    with pytest.raises(ValueError):
        parse_edge_type("invalid")


def test_process_kwargs_list_length_validation():
    with pytest.raises(ValueError):
        _process_kwargs(units=[8, 16], activation=["relu"])


# This tests raises an error during integration workflow, so for now it is skipped
# TODO: fix
@pytest.mark.skip()
def test_dense_nn_predict(fit_dense_nn_model):
    ts_pred = fit_dense_nn_model.predict(use_test=True)
    ts_for_testing = fit_dense_nn_model._test_ts

    assert isinstance(ts_pred, Timeseries)
    assert ts_pred.targets.shape == ts_for_testing.targets.shape
    assert ts_pred.targets.names == ts_for_testing.targets.names
