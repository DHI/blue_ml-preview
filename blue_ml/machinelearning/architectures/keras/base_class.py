import numpy as np
import tensorflow as tf

from typing import Optional

from blue_ml.machinelearning.architectures.base_class import BlueMLModel
from blue_ml.machinelearning.windowgenerator import WindowGenerator
from blue_ml.timeseries import Timeseries


class BlueKerasSequential(BlueMLModel):
    def __init__(self, seq_model, timesteps_width=1):
        self._initialize_train_test_slices()
        self.model = seq_model
        self.window = WindowGenerator(
            timesteps_input=timesteps_width, timesteps_output=1, shift=0
        )
        loss = [tf.losses.MeanSquaredError()]
        optimizer = tf.optimizers.Adam()
        metrics = [tf.metrics.MeanAbsoluteError()]

        self.model.compile(loss=loss, optimizer=optimizer, metrics=metrics)

    def fit(
        self,
        ts: Timeseries,
        ts_val: Optional[Timeseries] = None,
        batch_size: int = 32,
        epochs: int = 20,
        callbacks=None,
        early_stopping_patience: int = 2,
    ):
        self.train_test_split(ts)
        train_features = self._train_ts.features
        train_targets = self._train_ts.targets

        self._target_names = train_targets.names
        self._feature_names = train_features.names

        if callbacks is None:
            monitor = "loss"
            if ts_val is not None:
                monitor = "val_loss"
            early_stopping = tf.keras.callbacks.EarlyStopping(
                monitor=monitor, patience=early_stopping_patience, mode="min"
            )
            callbacks = [early_stopping]

        xy_train = self.window(
            train_features.values,
            train_targets.values,
            batch_size=batch_size,
        )

        if ts_val is not None:
            ts_val = self.window(
                ts_val.features.values,
                ts_val.targets.values,
                batch_size=batch_size,
            )

        self.model.fit(
            xy_train,
            epochs=epochs,
            callbacks=callbacks,
            validation_data=ts_val,
        )

    def predict(self, ts: Optional[Timeseries] = None, *, use_test: bool = False):
        ts = self._set_ts_for_prediction(ts, use_test)
        # Create windowed dataset
        ts_window = self.window.make_dataset(ts.features.values, shuffle=False)

        # Predict
        nd_pred = self.model.predict(
            ts_window
        )  # shape of (batch size, sequence length, targets)
        nd_pred = nd_pred.reshape(-1, ts.n_targets)

        # Use input timeseries as template
        ts_pred = ts.copy()
        # Trim time series (window-length - 1)
        ts_pred = ts_pred.isel(
            time=slice(self.window.total_window_size - 1, None)
        )  # TODO: This may not work if there is a shift

        # TODO: guarantee that value assignments match item in case of multi-target
        # Populate targets
        for i, item in enumerate(ts_pred.targets.names):
            ts_pred[item].values = nd_pred[:, i]

        return ts_pred


# TODO: Is this class used? Need to incorporate MLUtils functions (like train_test_split)
class BlueKerasFunctional(BlueMLModel):
    def __init__(self):
        self._initialize_train_test_slices()
        print(1)

    def compile(self, func_model):
        self.model = func_model
        self.n_outputs = len(self.model.outputs)
        self.output_names = self.model.output_names
        # loss = {n: tf.losses.MeanSquaredError() for n in self.output_names}
        loss = [tf.losses.MeanSquaredError()] * self.n_outputs
        optimizer = tf.optimizers.Adam()
        # metrics = {n: tf.metrics.MeanAbsoluteError() for n in self.output_names}
        metrics = [tf.metrics.MeanAbsoluteError()] * self.n_outputs

        self.model.compile(loss=loss, optimizer=optimizer, metrics=metrics)

    def fit(
        self,
        ts: Timeseries,
        ts_val: Timeseries = None,
        batch_size=32,
        epochs=20,
        callbacks=None,
        early_stopping_patience=2,
    ):
        self.train_test_split(ts)
        train_features = self._train_ts.features
        train_targets = self._train_ts.targets

        self._target_names = train_targets.names
        self._feature_names = train_features.names
        # TODO: Implement callbacks
        # if callbacks is None:
        #     monitor = "loss"
        #     if series_val is not None:
        #         monitor = "val_loss"
        #     early_stopping = tf.keras.callbacks.EarlyStopping(
        #         monitor=monitor, patience=early_stopping_patience, mode="min"
        #     )
        #     callbacks = [early_stopping]
        if self.tree[0] == "1":
            x_train = [train_features.values]
        else:
            x_train = [train_features.values] * self.n_targets

        y_train = {
            self.output_names[i]: train_targets.values[:, i]
            for i in range(self.n_outputs)
        }
        if self.n_targets == 1:
            y_train = list(y_train.values())

        if ts_val is not None:
            raise NotImplementedError(
                "Validation data not implemented for multi-output models"
            )

        self.model.fit(
            x_train,
            y_train,
            batch_size=batch_size,
            epochs=epochs,
            # callbacks=callbacks,
            # validation_data=ts_val,
        )

    def predict(self, ts: Optional[Timeseries] = None, *, use_test: bool = False):
        ts = self._set_ts_for_prediction(ts, use_test)

        X_ = ts.features.values
        # Predict
        ## Get data
        if self.tree[0] == "1":
            x_pred = [X_]
        else:
            x_pred = [X_] * self.n_targets
        ## Predict
        prediction = self.model.predict(x_pred)
        # shape(n_targets, sequence length, batch size?=1)
        # reshape
        nd_pred = (
            np.array(prediction).reshape(self.n_targets, -1).T
        )  # shape(sequence length, n_targets)

        # To Timeseries
        ## Use input timeseries as template
        ts_pred = Timeseries(features=ts.features.to_dataframe())
        ## Populate targets
        ts_pred.add_targets(nd_pred, names=self.target_names, time=ts_pred.time)

        return ts_pred

    def plot_model(self):
        return tf.keras.utils.plot_model(
            self.model, show_shapes=True, show_layer_names=True, rankdir="TB"
        )
