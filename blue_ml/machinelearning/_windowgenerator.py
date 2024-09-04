import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf


class WindowGenerator:
    """This class can:
        - Handle the indexes and offsets as shown in the diagrams above.
        - Split windows of features into (features, labels) pairs.
        - Plot the content of the resulting windows.
        - Efficiently generate batches of these windows from the training, evaluation, and test data, using tf.data.Datasets.

    see https://www.tensorflow.org/tutorials/structured_data/time_series

    """

    def __init__(self, timesteps_input, timesteps_output=1, shift=0, batchsize=32):

        # Some settings
        self.batchsize = batchsize

        # Work out the window parameters.
        self.timesteps_input = timesteps_input
        self.timesteps_output = timesteps_output
        self.shift = shift

        self.total_window_size = timesteps_input + shift

        self.input_slice = slice(0, timesteps_input)
        self.input_indices = np.arange(self.total_window_size)[self.input_slice]

        self.label_start = self.total_window_size - self.timesteps_output
        self.labels_slice = slice(self.label_start, None)
        self.label_indices = np.arange(self.total_window_size)[self.labels_slice]

    def __repr__(self):
        return "\n".join(
            [
                f"Total window size: {self.total_window_size}",
                f"Input indices: {self.input_indices}",
                f"Label indices: {self.label_indices}",
            ]
        )

    def summary(self):
        print(
            "; ".join(
                [
                    f"Total window size: {self.total_window_size}",
                    f"Input indices: {self.input_indices}",
                    f"Label indices: {self.label_indices}",
                ]
            )
        )

    def split_window(self, features, arg1):
        print(arg1)

        """Given a list of consecutive inputs, the split_window method will convert them to a window of inputs and a window of labels."""
        inputs = features[:, self.input_slice, : self.no_features]
        labels = features[:, self.labels_slice, self.no_features :]
        """if self.label_columns is not None:
            labels = tf.stack(
                [labels[:, :, self.label_columns_indices[name]] for name in self.label_columns_indices],
                axis=-1)"""

        # Slicing doesn't preserve static shape information, so set the shapes
        # manually. This way the `tf.data.Datasets` are easier to inspect.
        inputs.set_shape([None, self.timesteps_input, None])
        labels.set_shape([None, self.timesteps_output, None])

        return inputs, labels

    def make_dataset(
        self, data, data_labels=None, shuffle=True, seed=None, batch_size=32
    ):
        """This  method will take a time series DataFrame and convert it
        to a tf.data.Dataset of (input_window, label_window) pairs using the
        tf.keras.utils.timeseries_dataset_from_array function
        """
        if data_labels is None:
            data = np.array(data, dtype=np.float32)
        else:
            n_features = data.shape[1]
            n_labels = data_labels.shape[1]
            data = np.concatenate([data, data_labels], axis=1, dtype=np.float32)

        def split_window(features):
            """Given a list of consecutive inputs, the split_window method will convert them to a window of inputs and a window of labels."""
            inputs = features[:, self.input_slice, :n_features]
            labels = features[:, self.labels_slice, n_features:]
            """if self.label_columns is not None:
                labels = tf.stack(
                    [labels[:, :, self.label_columns_indices[name]] for name in self.label_columns_indices],
                    axis=-1)"""

            # Slicing doesn't preserve static shape information, so set the shapes
            # manually. This way the `tf.data.Datasets` are easier to inspect.
            inputs.set_shape([None, self.timesteps_input, None])
            labels.set_shape([None, self.timesteps_output, None])

            return inputs, labels

        # produce batches of timeseries inputs and targets.
        ds = tf.keras.utils.timeseries_dataset_from_array(
            data=data,
            targets=None,
            sequence_length=self.total_window_size,
            sequence_stride=1,
            seed=seed,
            shuffle=shuffle,
            batch_size=batch_size,
        )

        if data_labels is not None:
            ds = ds.map(split_window)

        return ds

    def __call__(self, data, data_labels=None, shuffle=True, seed=None, batch_size=32):
        return self.make_dataset(
            data,
            data_labels=data_labels,
            shuffle=shuffle,
            seed=seed,
            batch_size=batch_size,
        )

    @property
    def example(self):
        """Get and cache an example batch of `inputs, labels` for plotting."""
        result = getattr(self, "_example", None)
        if result is None:
            # No example batch was found, so get one from the `.train` dataset
            result = next(iter(self.train))
            # And cache it for next time
            self._example = result
        return result


class _WindowGeneratorLegacy:
    """This class can:
        - Handle the indexes and offsets as shown in the diagrams above.
        - Split windows of features into (features, labels) pairs.
        - Plot the content of the resulting windows.
        - Efficiently generate batches of these windows from the training, evaluation, and test data, using tf.data.Datasets.

    see https://www.tensorflow.org/tutorials/structured_data/time_series

    """

    def __init__(
        self,
        timesteps_input,
        timesteps_output,
        shift,
        train_df,
        val_df,
        test_df,
        batchsize=32,
    ):
        # Store the raw data.
        self.train_df = train_df
        self.val_df = val_df
        self.test_df = test_df

        # Some settings
        self.batchsize = batchsize

        # Work out the label column indices.
        label_columns = train_df.labels.columns
        self.label_columns = label_columns
        feature_columns = train_df.features.columns
        self.columns = feature_columns
        self.no_features = len(self.columns)
        self.no_labels = len(self.label_columns)

        self.label_columns_indices = {
            name: i + self.no_features for i, name in enumerate(train_df.labels.columns)
        }
        self.column_indices = {
            name: i for i, name in enumerate(train_df.features.columns)
        }

        # Work out the window parameters.
        self.timesteps_input = timesteps_input
        self.timesteps_output = timesteps_output
        self.shift = shift

        self.total_window_size = timesteps_input + shift

        self.input_slice = slice(0, timesteps_input)
        self.input_indices = np.arange(self.total_window_size)[self.input_slice]

        self.label_start = self.total_window_size - self.timesteps_output
        self.labels_slice = slice(self.label_start, None)
        self.label_indices = np.arange(self.total_window_size)[self.labels_slice]

    def __repr__(self):
        return "\n".join(
            [
                f"Total window size: {self.total_window_size}",
                f"Input indices: {self.input_indices}",
                f"Label indices: {self.label_indices}",
                f"Label column name(s): {self.label_columns}",
            ]
        )

    def split_window(self, features):
        """Given a list of consecutive inputs, the split_window method will convert them to a window of inputs and a window of labels."""
        inputs = features[:, self.input_slice, : self.no_features]
        labels = features[:, self.labels_slice, self.no_features :]
        """if self.label_columns is not None:
            labels = tf.stack(
                [labels[:, :, self.label_columns_indices[name]] for name in self.label_columns_indices],
                axis=-1)"""

        # Slicing doesn't preserve static shape information, so set the shapes
        # manually. This way the `tf.data.Datasets` are easier to inspect.
        inputs.set_shape([None, self.timesteps_input, None])
        labels.set_shape([None, self.timesteps_output, None])

        return inputs, labels

    def plot(self, model=None, plot_col="T (degC)", max_subplots=3):
        """plot method that allows a simple visualization of the split window:"""
        inputs, labels = self.example
        plt.figure(figsize=(12, 8))
        plot_col_index = self.column_indices[plot_col]
        max_n = min(max_subplots, len(inputs))
        for n in range(max_n):
            plt.subplot(max_n, 1, n + 1)
            plt.ylabel(f"{plot_col} [normed]")
            plt.plot(
                self.input_indices,
                inputs[n, :, plot_col_index],
                label="Inputs",
                marker=".",
                zorder=-10,
            )

            if self.label_columns:
                label_col_index = self.label_columns_indices.get(plot_col, None)
            else:
                label_col_index = plot_col_index

            if label_col_index is None:
                continue

            plt.scatter(
                self.label_indices,
                labels[n, :, label_col_index],
                edgecolors="k",
                label="Labels",
                c="#2ca02c",
                s=64,
            )
            if model is not None:
                predictions = model(inputs)
                plt.scatter(
                    self.label_indices,
                    predictions[n, :, label_col_index],
                    marker="X",
                    edgecolors="k",
                    label="Predictions",
                    c="#ff7f0e",
                    s=64,
                )

            if n == 0:
                plt.legend()

        plt.xlabel("Time [h]")

    def make_dataset(self, data):
        """This  method will take a time series DataFrame and convert it
        to a tf.data.Dataset of (input_window, label_window) pairs using the
        tf.keras.utils.timeseries_dataset_from_array function
        """
        data = np.array(data, dtype=np.float32)

        # produce batches of timeseries inputs and targets.
        ds = tf.keras.utils.timeseries_dataset_from_array(
            data=data,
            targets=None,
            sequence_length=self.total_window_size,
            sequence_stride=1,
            shuffle=True,
            batch_size=self.batchsize,
        )

        ds = ds.map(self.split_window)

        return ds

    @property
    def train(self):
        return self.make_dataset(
            np.concatenate(
                [self.train_df.features.values, self.train_df.labels.values], axis=1
            )
        )

    @property
    def val(self):
        return self.make_dataset(
            np.concatenate(
                [self.val_df.features.values, self.val_df.labels.values], axis=1
            )
        )

    @property
    def test(self):
        return self.make_dataset(
            np.concatenate(
                [self.test_df.features.values, self.test_df.labels.values], axis=1
            )
        )

    @property
    def example(self):
        """Get and cache an example batch of `inputs, labels` for plotting."""
        result = getattr(self, "_example", None)
        if result is None:
            # No example batch was found, so get one from the `.train` dataset
            result = next(iter(self.train))
            # And cache it for next time
            self._example = result
        return result
