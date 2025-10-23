from typing import Optional, Union

import keras  # type: ignore
import numpy as np
from xarray import Dataset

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
        loss = [keras.losses.MeanSquaredError()]
        optimizer = keras.optimizers.Adam()
        metrics = [keras.metrics.MeanAbsoluteError()]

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

        # Ensure _train_ts is not None after splitting
        if self._train_ts is None:
            raise ValueError("Training data is None after train_test_split")

        train_features = self._train_ts.features
        train_targets = self._train_ts.targets

        self._target_names = train_targets.names
        self._feature_names = train_features.names

        if callbacks is None:
            monitor = "loss"
            if ts_val is not None:
                early_stopping = keras.callbacks.EarlyStopping(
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
        ts_feat = self._set_ts_for_prediction(ts, use_test)
        # Create windowed dataset
        ts_window = self.window.make_dataset(ts_feat.values, shuffle=False)

        # Predict
        nd_pred = self.model.predict(
            ts_window
        )  # shape of (batch size, sequence length, targets)
        nd_pred = nd_pred.reshape(-1, self.n_targets)

        ## Trim features based on window size
        # as_xarray, (TimeseriesData does not have isel)
        ds_feat = ts_feat.as_xarray().isel(
            time=slice(self.window.total_window_size - 1, None)
        )

        ## Construct "TimeseriesData" in xarray format
        ds_pred = Dataset(
            data_vars={x: ("time", v) for x, v in zip(self._target_names, nd_pred.T)},
            coords={
                "time": ds_feat.time,
            },
        )

        ts_out = Timeseries(
            features=ds_feat,
            targets=ds_pred,
        )
        return ts_out


class BlueKerasFunctional(BlueMLModel):
    def __init__(self) -> None:
        self._initialize_train_test_slices()
        self.tree: list[str] = ["1"]  # Default configuration
        self.output_names: list[str] = []
        print(1)

    def compile(self, func_model) -> None:
        self.model = func_model
        self.n_outputs = len(self.model.outputs)

        # Initialize output names based on model outputs
        self.output_names = [f"output_{i}" for i in range(self.n_outputs)]

        # loss = {n: keras.losses.MeanSquaredError() for n in self.output_names}
        loss = [keras.losses.MeanSquaredError()] * self.n_outputs
        optimizer = keras.optimizers.Adam()
        # metrics = {n: keras.metrics.MeanAbsoluteError() for n in self.output_names}
        metrics = [keras.metrics.MeanAbsoluteError()] * self.n_outputs

        self.model.compile(loss=loss, optimizer=optimizer, metrics=metrics)

    def fit(
        self,
        ts: Timeseries,
        ts_val: Optional[Timeseries] = None,
        batch_size=32,
        epochs=20,
        callbacks=None,
        early_stopping_patience=2,
    ):
        self.train_test_split(ts)

        # Ensure _train_ts is not None after splitting
        if self._train_ts is None:
            raise ValueError("Training data is None after train_test_split")

        train_features = self._train_ts.features
        train_targets = self._train_ts.targets

        self._target_names = train_targets.names
        self._feature_names = train_features.names
        
        if callbacks is None:
            monitor = "loss"
            if ts_val is not None:
                monitor = "val_loss"
            early_stopping = keras.callbacks.EarlyStopping(
                monitor=monitor, patience=early_stopping_patience, mode="min"
            )
            callbacks = [early_stopping]
        
        if self.tree[0] == "1":
            x_train = [train_features.values]
        else:
            x_train = [train_features.values] * self.n_targets

        y_train_dict = {
            self.output_names[i]: train_targets.values[:, i]
            for i in range(self.n_outputs)
        }
        # Use appropriate format for Keras training
        y_train: Union[dict, list] = (
            list(y_train_dict.values()) if self.n_targets == 1 else y_train_dict
        )

        validation_data = None
        if ts_val is not None:
            val_features = ts_val.features
            val_targets = ts_val.targets
            
            if self.tree[0] == "1":
                x_val = [val_features.values]
            else:
                x_val = [val_features.values] * self.n_targets
            
            y_val_dict = {
                self.output_names[i]: val_targets.values[:, i]
                for i in range(self.n_outputs)
            }
            y_val: Union[dict, list] = (
                list(y_val_dict.values()) if self.n_targets == 1 else y_val_dict
            )
            validation_data = (x_val, y_val)

        self.model.fit(
            x_train,
            y_train,
            batch_size=batch_size,
            epochs=epochs,
            callbacks=callbacks,
            validation_data=validation_data,
        )

    def predict(self, ts: Optional[Timeseries] = None, *, use_test: bool = False):
        ts_feat = self._set_ts_for_prediction(ts, use_test)

        X_ = ts_feat.values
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
        ## Construct "TimeseriesData" in xarray format
        ds_pred = Dataset(
            data_vars={x: ("time", v) for x, v in zip(self._target_names, nd_pred.T)},
            coords={
                "time": ts_feat.time,
            },
        )

        ts_out = Timeseries(features=ts_feat, targets=ds_pred)
        return ts_out

    def plot_model(self):
        return keras.utils.plot_model(
            self.model, show_shapes=True, show_layer_names=True, rankdir="TB"
        )
