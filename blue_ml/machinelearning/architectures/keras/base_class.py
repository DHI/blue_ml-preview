"""Base class for Keras model architectures."""

import copy
from typing import Optional, Union

import keras  # type: ignore
import numpy as np
from xarray import Dataset

from blue_ml.machinelearning.architectures.base_class import BlueMLModel
from blue_ml.machinelearning.windowgenerator import WindowGenerator
from blue_ml.timeseries import Timeseries


class BlueKerasModel(BlueMLModel):
    """Base class for Keras neural network models.

    This class provides common functionality for Keras models, including train/test
    splitting, feature/target name management, and prediction handling. It serves
    as a parent class for specific Keras architectures like sequential and functional models.
    """

    def __init__(self):
        self._initialize_train_test_slices()
        self._feature_names = []
        self._target_names = []

    @property
    def loss(self):
        """Get the loss function used by the model."""
        return self._loss

    @loss.setter
    def loss(self, value):
        """Set the loss function for the model."""
        if isinstance(value, str):
            if value == "mse":
                self._loss = keras.losses.MeanSquaredError()
            elif value == "mae":
                self._loss = keras.losses.MeanAbsoluteError()
            elif value == "huber":
                self._loss = keras.losses.Huber()
            else:
                raise ValueError(f"Unsupported loss type: {value}")
        elif isinstance(value, keras.losses.Loss):
            self._loss = value
        elif callable(value):
            self._loss = value
        else:
            raise ValueError(f"Unsupported loss type: {value}")

    def write(self, filename: str):
        """Write the model to a file.

        Parameters
        ----------
        filename : str
            Path to the output file
        """
        self_copy = self.copy()
        # Remove the loss function from the copy to avoid serialization issues
        # We don't need the loss, as it will be a fitted model.
        if hasattr(self_copy, "_loss"):
            del self_copy._loss
        return BlueMLModel.write(self_copy, filename)


class BlueKerasSequential(BlueKerasModel):
    """Base class for sequential Keras neural network models.

    This class provides a wrapper for Keras sequential models with windowed
    time series data support. It handles train/test splitting, windowing,
    and prediction for sequential architectures like LSTM and GRU.

    Parameters
    ----------
    seq_model : keras.Sequential
        Compiled sequential Keras model
    timesteps_width : int, optional
        Number of timesteps to use as input window, by default 1

    Attributes
    ----------
    model : keras.Sequential
        The underlying Keras sequential model
    window : WindowGenerator
        Window generator for creating time series batches
    """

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
        """Train the sequential model on time series data.

        Automatically applies train/test splitting, creates windowed batches,
        and trains the model with optional validation data and early stopping.

        Parameters
        ----------
        ts : Timeseries
            Training time series data with features and targets
        ts_val : Timeseries, optional
            Validation time series data, by default None
        batch_size : int, optional
            Number of samples per batch, by default 32
        epochs : int, optional
            Number of training epochs, by default 20
        callbacks : list, optional
            Keras callbacks to use during training, by default None
            If None and ts_val is provided, adds EarlyStopping callback
        early_stopping_patience : int, optional
            Number of epochs with no improvement before stopping, by default 2

        Raises
        ------
        ValueError
            If training data is None after train_test_split
        """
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
        """Generate predictions using the trained sequential model.

        Creates windowed batches from input data and generates predictions,
        trimming the output to match the window size constraints.

        Parameters
        ----------
        ts : Timeseries, optional
            Input time series data, by default None
            If None, uses test data from train_test_split
        use_test : bool, optional
            Whether to use test data for prediction, by default False

        Returns
        -------
        Timeseries
            Time series with features and predicted targets
        """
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


class BlueKerasFunctional(BlueKerasModel):
    """Base class for functional Keras neural network models.

    This class provides a wrapper for Keras functional API models with support
    for multiple input/output configurations. It handles complex network topologies
    including shared vs independent inputs and outputs.

    Attributes
    ----------
    tree : list of str
        Edge configuration defining input/output structure
        Each element is either "1" (shared) or "N" (independent per target)
    output_names : list of str
        Names for each output layer
    model : keras.Model
        The underlying Keras functional model
    n_outputs : int
        Number of output layers in the model
    """

    def __init__(self) -> None:
        super().__init__()
        self.tree: list[str] = ["1"]  # Default configuration
        self.output_names: list[str] = []

    def compile(self, func_model) -> None:
        """Compile the functional model with loss, optimizer, and metrics.

        Sets up the model for training with mean squared error loss and
        Adam optimizer.

        Parameters
        ----------
        func_model : keras.Model
            Functional Keras model to compile
        """
        self.model = func_model
        self.n_outputs = len(self.model.outputs)

        # Initialize output names based on model outputs
        self.output_names = [f"output_{i}" for i in range(self.n_outputs)]

        # Use a dict mapping output names to independent loss instances to avoid
        # shared-state issues with stateful or custom loss objects.
        loss = {n: copy.deepcopy(self.loss) for n in self.output_names}
        optimizer = keras.optimizers.Adam()
        metrics = {n: keras.metrics.MeanAbsoluteError() for n in self.output_names}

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
        """Train the functional model on time series data.

        Automatically applies train/test splitting and configures inputs/outputs
        based on the model's edge structure (tree).

        Parameters
        ----------
        ts : Timeseries
            Training time series data with features and targets
        ts_val : Timeseries, optional
            Validation time series data, by default None
        batch_size : int, optional
            Number of samples per batch, by default 32
        epochs : int, optional
            Number of training epochs, by default 20
        callbacks : list, optional
            Keras callbacks to use during training, by default None
            If None, adds EarlyStopping callback
        early_stopping_patience : int, optional
            Number of epochs with no improvement before stopping, by default 2

        Raises
        ------
        ValueError
            If training data is None after train_test_split
        """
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

        x_train = [train_features.values]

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

            x_val = [val_features.values]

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
        """Generate predictions using the trained functional model.

        Configures inputs based on the model's edge structure and generates
        predictions for all outputs.

        Parameters
        ----------
        ts : Timeseries, optional
            Input time series data, by default None
            If None, uses test data from train_test_split
        use_test : bool, optional
            Whether to use test data for prediction, by default False

        Returns
        -------
        Timeseries
            Time series with features and predicted targets
        """
        ts_feat = self._set_ts_for_prediction(ts, use_test)

        X_ = ts_feat.values
        # Predict
        ## Get data

        x_pred = [X_]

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
        """Generate a visualization of the model architecture.

        Returns
        -------
        Image
            Keras model plot showing layer structure and connections
        """
        return keras.utils.plot_model(
            self.model, show_shapes=True, show_layer_names=True, rankdir="TB"
        )
