# from blue_ml import Timeseries


# def test_lstm_predict(fit_lstm_model, test_ts, timesteps_width):
#     ts_pred = fit_lstm_model.predict(test_ts)

#     assert isinstance(ts_pred, Timeseries)
#     assert (
#         ts_pred.targets.values.shape[0]
#         == test_ts.targets.values.shape[0] - timesteps_width + 1
#     )
#     assert ts_pred.targets.values.shape[1] == test_ts.targets.values.shape[1]
#     assert ts_pred.targets.names == test_ts.targets.names


# def test_dense_nn_predict(fit_dense_nn_model, test_ts):
#     ts_pred = fit_dense_nn_model.predict(test_ts)

#     assert isinstance(ts_pred, Timeseries)
#     assert ts_pred.targets.values.shape == test_ts.targets.values.shape
#     assert ts_pred.targets.names == test_ts.targets.names
