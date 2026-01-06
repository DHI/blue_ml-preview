import numpy as np


def assert_read_write_standard(tmpdir, fitted_model):
    from blue_ml import machinelearning
    filepath = tmpdir.mkdir("sub").join("test_write_read.zip")
    fitted_model.write(filepath)
    model_from_memory = machinelearning.read(filepath)
    ts_pred_memory = model_from_memory.predict(use_test=True)

    ts_pred = fitted_model.predict(use_test=True)

    assert np.allclose(ts_pred.values, ts_pred_memory.values)


def assert_read_write_onnx(tmpdir, fitted_model):
    from blue_ml import machinelearning
    fitted_onx = fitted_model.to_onnx_model()

    filepath = tmpdir.mkdir("sub").join("test_write_read.zip")
    fitted_onx.write(filepath)
    model_from_memory = machinelearning.read(filepath)
    ts_pred_memory = model_from_memory.predict(use_test=True)

    ts_pred = fitted_model.predict(use_test=True)

    assert np.allclose(ts_pred.values, ts_pred_memory.values)


def test_dense_nn_readwrite(tmpdir, fit_dense_nn_model):
    assert_read_write_standard(tmpdir, fit_dense_nn_model)


def test_lstm_nn_readwrite(tmpdir, fit_lstm_model):
    assert_read_write_standard(tmpdir, fit_lstm_model)


def test_blueridge_readwrite(tmpdir, fit_ridge_model):
    assert_read_write_onnx(tmpdir, fit_ridge_model)


def test_linear_readwrite(tmpdir, fit_linear_model):
    assert_read_write_onnx(tmpdir, fit_linear_model)


def test_gboost_readwrite(tmpdir, fit_gboost_model):
    assert_read_write_onnx(tmpdir, fit_gboost_model)
