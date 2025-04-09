import pytest
from blue_ml import Timeseries
from blue_ml.io._io import ZipIO
from io import BytesIO
import numpy as np


def assert_read_write_standard(fitted_model, ts_for_testing):
    model_to_memory = BytesIO()
    fitted_model.write(model_to_memory)
    model_from_memory = ZipIO.read_zip(model_to_memory)["blue_ml_model"]
    ts_pred_memory = model_from_memory.predict(ts_for_testing)

    ts_pred = fitted_model.predict(ts_for_testing)

    assert np.allclose(ts_pred.values, ts_pred_memory.values)


def assert_read_write_onnx(fitted_model, ts_for_testing):
    fitted_onx = fitted_model.to_onnx_model()

    model_to_memory = BytesIO()
    fitted_onx.write(model_to_memory)
    model_from_memory = ZipIO.read_zip(model_to_memory)["blue_ml_model"]
    ts_pred_memory = model_from_memory.predict(ts_for_testing)

    ts_pred = fitted_model.predict(ts_for_testing)

    assert np.allclose(ts_pred.values, ts_pred_memory.values)


def test_dense_nn_readwrite(fit_dense_nn_model, ts_for_testing):
    assert_read_write_standard(fit_dense_nn_model, ts_for_testing)


def test_lstm_nn_readwrite(fit_lstm_model, ts32bit_for_testing):
    assert_read_write_standard(fit_lstm_model, ts32bit_for_testing)


def test_blueridge_readwrite(fit_ridge_model, ts32bit_for_testing):
    assert_read_write_onnx(fit_ridge_model, ts32bit_for_testing)


def test_linear_readwrite(fit_linear_model, ts32bit_for_testing):
    assert_read_write_onnx(fit_linear_model, ts32bit_for_testing)


def test_gboost_readwrite(fit_gboost_model, ts32bit_for_testing):
    assert_read_write_onnx(fit_gboost_model, ts32bit_for_testing)
