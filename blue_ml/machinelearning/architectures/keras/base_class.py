import numpy as np
import tensorflow as tf

from blue_ml.machinelearning.architectures.base_class import BlueMLModel
from blue_ml.machinelearning.windowgenerator import WindowGenerator
from blue_ml.timeseries import Timeseries


class BlueKerasSequential(BlueMLModel):
    def __init__(self, seq_model, timesteps_width=1):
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
        series: Timeseries,
        series_val: Timeseries = None,
        batch_size=32,
        epochs=20,
        callbacks=None,
        early_stopping_patience=2,
    ):
        self._target_names = series.targets.names
        self._feature_names = series.features.names
        if callbacks is None:
            monitor = "loss"
            if series_val is not None:
                monitor = "val_loss"
            early_stopping = tf.keras.callbacks.EarlyStopping(
                monitor=monitor, patience=early_stopping_patience, mode="min"
            )
            callbacks = [early_stopping]

        xy_train = self.window(
            series.features.values,
            series.targets.values,
            batch_size=batch_size,
        )

        if series_val is not None:
            series_val = self.window(
                series_val.features.values,
                series_val.targets.values,
                batch_size=batch_size,
            )

        self.model.fit(
            xy_train,
            epochs=epochs,
            callbacks=callbacks,
            validation_data=series_val,
        )

    def predict(self, series: Timeseries):
        # Convert Ts and TsItem to Ts. Avoids errors when calling series.features
        series = Timeseries(series)

        # Create windowed dataset
        ts_window = self.window.make_dataset(series.features.values, shuffle=False)

        # Predict
        nd_pred = self.model.predict(
            ts_window
        )  # shape of (batch size, sequence length, targets)

        # reshape
        nd_pred = nd_pred.reshape(-1, self.n_targets)
        # To Dataframe
        ## Column names
        column_labels = list(self.target_names)

        # To Timeseries
        ## Use input timeseries as template
        ts_pred = series.copy()
        ## Trim time series (window-length - 1)
        ts_pred = ts_pred.isel(
            time=slice(self.window.total_window_size - 1, None)
        )  # TODO: This may not work if there is a shift
        ## Remove any targets in timeseries, if any
        ts_pred = ts_pred.drop(ts_pred.targets.names)
        ## Populate targets
        ts_pred.add_targets(nd_pred, names=column_labels, time=ts_pred.time)

        return ts_pred


class BlueKerasFunctional(BlueMLModel):
    def __init__(self):
        pass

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
        series: Timeseries,
        series_val: Timeseries = None,
        batch_size=32,
        epochs=20,
        callbacks=None,
        early_stopping_patience=2,
    ):
        self._target_names = series.targets.names
        self._feature_names = series.features.names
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
            x_train = [series.features.values]
        else:
            x_train = [series.features.values] * self.n_targets

        y_train = {
            self.output_names[i]: series.targets.values[:, i]
            for i in range(self.n_outputs)
        }
        if self.n_targets == 1:
            y_train = list(y_train.values())

        if series_val is not None:
            raise NotImplementedError(
                "Validation data not implemented for multi-output models"
            )

        self.model.fit(
            x_train,
            y_train,
            batch_size=batch_size,
            epochs=epochs,
            # callbacks=callbacks,
            # validation_data=series_val,
        )

    def predict(self, series: Timeseries):
        # Convert Ts and TsItem to Ts. Avoids errors when calling series.features
        series = Timeseries(series)

        # Predict
        ## Get data
        if self.tree[0] == "1":
            x_pred = [series.features.values]
        else:
            x_pred = [series.features.values] * self.n_targets
        ## Predict
        nd_pred = np.array(
            self.model.predict(x_pred)
        )  # shape(n_targets, sequence length, batch size?=1)
        # reshape
        nd_pred = nd_pred.reshape(
            self.n_targets, -1
        ).T  # shape(sequence length, n_targets)

        # Crete output timeseries
        ## Column names
        column_labels = list(self.target_names)

        # To Timeseries
        ## Use input timeseries as template
        ts_pred = series.copy()
        ## Remove any targets in timeseries, if any
        ts_pred = ts_pred.drop(ts_pred.targets.names)
        ## Populate targets
        ts_pred.add_targets(nd_pred, names=column_labels, time=ts_pred.time)

        return ts_pred

    def plot_model(self):
        return tf.keras.utils.plot_model(
            self.model, show_shapes=True, show_layer_names=True, rankdir="TB"
        )
