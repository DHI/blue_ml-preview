import tensorflow as tf
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from ._windowgenerator import WindowGenerator
from ..timeseries import Timeseries


class ModelSetup:
    """
    Class for handling the model setup and window functions.

    """

    def __init__(
        self,
        model,
        loss,
        optimizer,
        timesteps_input=1,
        window=None,
        metrics=None,
        callbacks=None,
    ):
        self.model = model

        self.loss = loss
        self.optimizer = optimizer
        self.metrics = metrics
        self.callbacks = callbacks

        # Window function
        if window is None:
            self.window = WindowGenerator(
                timesteps_input=timesteps_input, timesteps_output=1, shift=0
            )
        else:
            self.window = window

        self.model.compile(loss=loss, optimizer=optimizer, metrics=metrics)

    @property
    def name(self):
        return self.model.name

    def compile(self):
        self.model.compile(
            loss=self.loss, optimizer=self.optimizer, metrics=self.metrics
        )

    def summary(self):
        if self.model.built:
            self.model.summary()
        else:
            print(f"Model: {self.model}")
        self.window.summary()
        print(f"Loss: {self.loss}")
        print(f"Metrics: {self.metrics}")
        print(f"Optimizer: {self.optimizer}")
        print(f"Callbacks: {self.callbacks}")

    @staticmethod
    def from_preset(preset):
        model = ModelSetup(
            model=preset["model"],
            window=preset["window"],
            loss=preset["loss"],
            optimizer=preset["optimizer"],
            metrics=preset["metrics"],
            callbacks=preset["callbacks"],
        )
        return model

    def fit(self, ts_train, ts_validate=None, batch_size=32, epochs=20, **kwargs):

        # Data handling
        if isinstance(ts_train, Timeseries):
            self.ts_train = ts_train
            self.feature_names = ts_train.features.names
            self.label_names = ts_train.labels.names
            self.n_labels = len(self.label_names)
            self.n_features = len(self.feature_names)

            nd_train_features = ts_train.features.values
            nd_train_labels = ts_train.labels.values

        else:
            # TODO: Add support for other data types
            raise NotImplementedError("Only Timeseries objects are supported")

        tf_train = self.window(
            nd_train_features, nd_train_labels, batch_size=batch_size
        )
        tf_validate = None
        if ts_validate is not None:
            self.ts_validate = ts_validate
            # Currently no way of handling earlystop monitor if validation is not specified
            tf_validate = self.window(
                ts_validate.features.values,
                ts_validate.labels.values,
                batch_size=batch_size,
            )

        self.history = self.model.fit(
            tf_train,
            epochs=epochs,
            validation_data=tf_validate,
            callbacks=self.callbacks,
            **kwargs,
        )

        return self.history

    def predict(self, ts, as_dataframe=True):
        if isinstance(ts, Timeseries):
            time_ax = ts.time
            ts = ts.features.values
        elif isinstance(ts, pd.DataFrame):
            time_ax = ts.index
            ts = ts.values
        elif isinstance(ts, np.ndarray):
            time_ax = None

        # Create windowed dataset
        ts_window = self.window.make_dataset(ts, shuffle=False)

        # Predict
        nd_pred = self.model.predict(ts_window)  # (batch size, sequence length, labels

        # reshape
        nd_pred = nd_pred.reshape(-1, self.n_labels)

        if as_dataframe:

            # To Dataframe
            ## Column names
            column_labels = list(self.label_names)
            ## Time ax window adjustment
            time_ax = time_ax[
                self.window.total_window_size - 1 :
            ]  # TODO: This may not work if there is a shift
            ## Df
            nd_pred = pd.DataFrame(nd_pred, index=time_ax, columns=column_labels)

        return nd_pred

    def plot_history(self):
        hist = pd.DataFrame(
            self.history.history, index=pd.Index(self.history.epoch, name="epoch")
        )

        plt.figure()
        plt.plot(hist.index, hist["loss"], label="Train")
        plt.plot(hist.index, hist["val_loss"], label="Validation")
        plt.legend()
        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.xlim(
            0,
        )
        plt.ylim(
            0,
        )

    def evaluate(self, ts_test=None):
        dict_score = {}
        dict_score["Validation"] = self.model.evaluate(
            self.window(
                self.ts_validate.features.values, self.ts_validate.labels.values
            ),
            verbose=0,
            return_dict=True,
        )

        if ts_test is not None:
            dict_score["Test"] = self.model.evaluate(
                self.window(ts_test.features.values, ts_test.labels.values),
                verbose=0,
                return_dict=True,
            )

        return dict_score


class ModelPresets:
    """Preset models for the timeseries prediction"""

    @staticmethod
    def linear():
        # The model
        seq_model = tf.keras.Sequential([tf.keras.layers.Dense(units=1)], name="Linear")

        # The window
        w = WindowGenerator(timesteps_input=1, timesteps_output=1, shift=0)

        # Model dictionary
        model = dict(model=seq_model, window=w)

        # Add the generic settings
        model.update(ModelPresets.generic_settings())

        return model

    @staticmethod
    def dense():
        # The model
        seq_model = tf.keras.Sequential(
            [
                tf.keras.layers.Dense(units=64, activation="relu"),
                tf.keras.layers.Dense(units=64, activation="relu"),
                tf.keras.layers.Dense(units=1),
            ],
            name="Dense",
        )

        # The window
        w = WindowGenerator(timesteps_input=1, timesteps_output=1, shift=0)

        # Model dictionary
        model = dict(model=seq_model, window=w)

        # Add the generic settings
        model.update(ModelPresets.generic_settings())

        return model

    @staticmethod
    def lstm(timesteps_input):
        seq_model = tf.keras.Sequential(
            [
                tf.keras.layers.LSTM(64, return_sequences=True),
                tf.keras.layers.LSTM(64, return_sequences=False),
                tf.keras.layers.Dense(units=1),
            ],
            name="LSTM",
        )

        # The window
        w = WindowGenerator(
            timesteps_input=timesteps_input, timesteps_output=1, shift=0
        )

        # Model dictionary
        model = dict(model=seq_model, window=w)

        # Add the generic settings
        model.update(ModelPresets.generic_settings())

        return model

    @staticmethod
    def conv(timesteps_input):
        seq_model = tf.keras.Sequential(
            [
                tf.keras.layers.Conv1D(
                    filters=32, kernel_size=(timesteps_input,), activation="relu"
                ),
                tf.keras.layers.Dense(units=32, activation="relu"),
                tf.keras.layers.Dense(units=1),
            ],
            name="ColvoluitonalNN",
        )

        # The window
        w = WindowGenerator(
            timesteps_input=timesteps_input, timesteps_output=1, shift=0
        )

        # Model dictionary
        model = dict(model=seq_model, window=w)

        # Add the generic settings
        model.update(ModelPresets.generic_settings())

        return model

    @staticmethod
    def multistepdense(timesteps_input):
        # The model
        seq_model = tf.keras.Sequential(
            [
                # Shape: (time, features) => (time*features)
                tf.keras.layers.Flatten(),
                tf.keras.layers.Dense(units=32, activation="relu"),
                tf.keras.layers.Dense(units=32, activation="relu"),
                tf.keras.layers.Dense(units=1),
                # Add back the time dimension.
                # Shape: (outputs) => (1, outputs)
                tf.keras.layers.Reshape([1, -1]),
            ],
            name="MultiStepDense",
        )

        # The window
        w = WindowGenerator(
            timesteps_input=timesteps_input, timesteps_output=1, shift=0
        )

        # Model dictionary
        model = dict(model=seq_model, window=w)

        # Add the generic settings
        model.update(ModelPresets.generic_settings())

        return model

    @staticmethod
    def generic_settings():
        # Loss
        loss = [tf.keras.losses.MeanSquaredError(), tf.keras.losses.MeanAbsoluteError()]

        # Optimizer
        optimizer = tf.keras.optimizers.Adam()

        # Metrics
        metrics = tf.keras.metrics.MeanAbsoluteError()

        # Early stopping
        early_stopping = tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=2, mode="min"
        )

        callbacks = [early_stopping]

        return {
            "loss": loss,
            "optimizer": optimizer,
            "metrics": metrics,
            "callbacks": callbacks,
        }
