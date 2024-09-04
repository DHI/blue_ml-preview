import tensorflow as tf
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from ._windowgenerator import WindowGenerator
from ._reporting import AutoReport
from ..timeseries import Timeseries


def _as_list(x):
    if x is None:
        return None
    if not hasattr(x, "__len__"):
        x = [x]
    return x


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

        # Autoreporting
        self.report = AutoReport(self)

    def __repr__(self):
        # LAYERS
        str_head = f"MODEL: '{self.name}'"
        str_built = f"Built: {self.model.built}"
        str_layers = "layers "
        for l in self.model.layers:
            str_layers = str_layers + "\n - " + str(l)

        def as_list(x):
            if x is None:
                return ["(none)"]
            if not hasattr(x, "__len__"):
                x = [x]
            return x

        def listed(name, lst):
            str_return = name
            for l in lst:
                str_return = str_return + "\n - " + str(l)
            return str_return

        str_loss = listed("LOSS", as_list(self.loss))
        str_opt = listed("OPTIMIZER", as_list(self.optimizer))
        str_metrics = listed("METRICS", as_list(self.metrics))
        str_callbacks = listed("CALLBACKS", as_list(self.callbacks))

        str_concat = "\n".join(
            [
                str_head,
                str_built,
                str_layers,
                str_loss,
                str_opt,
                str_metrics,
                str_callbacks,
            ]
        )

        return str_concat

    @property
    def name(self):
        return self.model.name

    @property
    def loss(self):
        return self._loss

    @loss.setter
    def loss(self, loss):
        self._loss = loss
        self.model.compile(
            loss=loss, optimizer=self.model.optimizer, metrics=self.model.metrics
        )

    @property
    def optimizer(self):
        return self._optimizer

    @optimizer.setter
    def optimizer(self, optimizer):
        self._optimizer = optimizer
        self.model.compile(
            loss=self.model.loss, optimizer=optimizer, metrics=self.model.metrics
        )

    @property
    def metrics(self):
        return self._metrics

    @metrics.setter
    def metrics(self, metrics):
        self._metrics = metrics
        self.model.compile(
            loss=self.model.loss, optimizer=self.model.optimizer, metrics=metrics
        )

    def compile(self):
        self.model.compile(
            loss=self.model.loss,
            optimizer=self.model.optimizer,
            metrics=self.model.metrics,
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
            self.n_labels = ts_train.n_labels
            self.n_features = ts_train.n_features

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


class _Loss:
    @staticmethod
    def mae():
        return tf.keras.losses.MeanAbsoluteError()

    @staticmethod
    def mse():
        return tf.keras.losses.MeanSquaredError()

    @staticmethod
    def mape():
        return tf.keras.losses.MeanAbsolutePercentageError()

    @staticmethod
    def huber():
        return tf.keras.losses.Huber()

    @staticmethod
    def logcosh():
        return tf.keras.losses.LogCosh()

    @staticmethod
    def msle():
        return tf.keras.losses.MeanSquaredLogarithmicError()

    @staticmethod
    def sparse_categorical_crossentropy():
        return tf.keras.losses.SparseCategoricalCrossentropy()

    @staticmethod
    def binary_crossentropy():
        return tf.keras.losses.BinaryCrossentropy()

    @staticmethod
    def kullback_leibler_divergence():
        return tf.keras.losses.KLDivergence()

    @staticmethod
    def cosine_similarity():
        return tf.keras.losses.CosineSimilarity()


class _Metrics:
    @staticmethod
    def mae():
        return tf.keras.metrics.MeanAbsoluteError()

    @staticmethod
    def mse():
        return tf.keras.metrics.MeanSquaredError()

    @staticmethod
    def mape():
        return tf.keras.metrics.MeanAbsolutePercentageError()

    @staticmethod
    def huber():
        return tf.keras.metrics.Huber()

    @staticmethod
    def logcosh():
        return tf.keras.metrics.LogCosh()

    @staticmethod
    def msle():
        return tf.keras.metrics.MeanSquaredLogarithmicError()

    @staticmethod
    def sparse_categorical_crossentropy():
        return tf.keras.metrics.SparseCategoricalCrossentropy()

    @staticmethod
    def binary_crossentropy():
        return tf.keras.metrics.BinaryCrossentropy()

    @staticmethod
    def kullback_leibler_divergence():
        return tf.keras.metrics.KLDivergence()

    @staticmethod
    def cosine_similarity():
        return tf.keras.metrics.CosineSimilarity()


class _Optimizer:
    @staticmethod
    def adam():
        return tf.keras.optimizers.Adam()

    @staticmethod
    def sgd():
        return tf.keras.optimizers.SGD()

    @staticmethod
    def rmsprop():
        return tf.keras.optimizers.RMSprop()

    @staticmethod
    def adagrad():
        return tf.keras.optimizers.Adagrad()

    @staticmethod
    def adadelta():
        return tf.keras.optimizers.Adadelta()

    @staticmethod
    def adamax():
        return tf.keras.optimizers.Adamax()

    @staticmethod
    def nadam():
        return tf.keras.optimizers.Nadam()

    @staticmethod
    def ftrl():
        return tf.keras.optimizers.Ftrl()

    @staticmethod
    def adamw():
        return tf.keras.optimizers.AdamW()

    @staticmethod
    def nesterov():
        return tf.keras.optimizers.SGD(nesterov=True)

    @staticmethod
    def adagrad():
        return tf.keras.optimizers.Adagrad()

    @staticmethod
    def adadelta():
        return tf.keras.optimizers.Adadelta()

    @staticmethod
    def adamax():
        return tf.keras.optimizers.Adamax()

    @staticmethod
    def nadam():
        return tf.keras.optimizers.Nadam()

    @staticmethod
    def ftrl():
        return tf.keras.optimizers.Ftrl()

    @staticmethod
    def adamw():
        return tf.keras.optimizers.AdamW()

    @staticmethod
    def nesterov():
        return tf.keras.optimizers.SGD(nesterov=True)

    @staticmethod
    def adagrad():
        return tf.keras.optimizers.Adagrad()

    @staticmethod
    def adadelta():
        return tf.keras.optimizers.Adadelta()

    @staticmethod
    def adamax():
        return tf.keras.optimizers.Adamax()

    @staticmethod
    def nadam():
        return tf.keras.optimizers.Nadam()

    @staticmethod
    def ftrl():
        return tf.keras.optimizers.Ftrl()

    @staticmethod
    def adamw():
        return tf.keras.optimizers.AdamW()

    @staticmethod
    def nesterov():
        return tf.keras.optimizers.SGD(nesterov=True)

    @staticmethod
    def adagrad():
        return tf.keras.optimizers.Adagrad()

    @staticmethod
    def adadelta():
        return tf.keras.optimizers.Adadelta()


class ModelPresets:
    """Preset models for the timeseries prediction"""

    LOSS = _Loss
    METRICS = _Metrics
    OPTIMIZER = _Optimizer

    @staticmethod
    def _set_params(loss, optimizer, metrics, callbacks):
        loss = ModelPresets._set_loss(loss)
        optimizer = ModelPresets._set_optimizer(optimizer)
        metrics = ModelPresets._set_metrics(metrics)
        callbacks = ModelPresets._set_callbacks(callbacks)

        return {
            "loss": loss,
            "optimizer": optimizer,
            "metrics": metrics,
            "callbacks": callbacks,
        }

    @staticmethod
    def _set_loss(loss="auto"):
        if isinstance(loss, str) and loss == "auto":
            return _as_list(ModelPresets.LOSS.mse())
        else:
            return _as_list(loss)

    @staticmethod
    def _set_optimizer(optimizer="auto"):
        if isinstance(optimizer, str) and optimizer == "auto":
            return ModelPresets.OPTIMIZER.adam()
        else:
            return optimizer

    @staticmethod
    def _set_metrics(metrics="auto"):
        if isinstance(metrics, str) and metrics == "auto":
            return _as_list(ModelPresets.METRICS.mae())
        else:
            return _as_list(metrics)

    @staticmethod
    def _set_callbacks(callbacks="auto"):
        if isinstance(callbacks, str) and callbacks == "auto":
            return _as_list(
                tf.keras.callbacks.EarlyStopping(
                    monitor="val_loss", patience=2, mode="min"
                )
            )
        else:
            return _as_list(callbacks)

    @staticmethod
    def linear(loss="auto", optimizer="auto", metrics="auto", callbacks="auto"):
        # The model
        seq_model = tf.keras.Sequential([tf.keras.layers.Dense(units=1)], name="Linear")

        # The window
        w = WindowGenerator(timesteps_input=1, timesteps_output=1, shift=0)

        # Model dictionary
        model = dict(model=seq_model, window=w)

        # Add the generic settings
        model.update(ModelPresets._set_params(loss, optimizer, metrics, callbacks))

        return model

    @staticmethod
    def dense(loss="auto", optimizer="auto", metrics="auto", callbacks="auto"):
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
        model.update(ModelPresets._set_params(loss, optimizer, metrics, callbacks))

        return model

    @staticmethod
    def lstm(
        timesteps_input, loss="auto", optimizer="auto", metrics="auto", callbacks="auto"
    ):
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
        model.update(ModelPresets._set_params(loss, optimizer, metrics, callbacks))

        return model

    @staticmethod
    def conv(
        timesteps_input, loss="auto", optimizer="auto", metrics="auto", callbacks="auto"
    ):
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
        model.update(ModelPresets._set_params(loss, optimizer, metrics, callbacks))

        return model

    @staticmethod
    def multistepdense(
        timesteps_input, loss="auto", optimizer="auto", metrics="auto", callbacks="auto"
    ):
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
        model.update(ModelPresets._set_params(loss, optimizer, metrics, callbacks))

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
