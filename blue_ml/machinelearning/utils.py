import pandas as pd
import numpy as np
import tensorflow as tf

from itertools import combinations
from typing import List, Tuple

import statsmodels.api as sm

from darts import TimeSeries
from darts.dataprocessing.transformers import Scaler
from darts.utils.model_selection import train_test_split


def get_lm_params(
    var1: pd.Series,
    var2: pd.Series,
) -> Tuple[float, float]:

    assert len(var1) == len(var2), "Series do not have equal length"

    n_samples = len(var1)

    res = sm.OLS(var2, np.array([np.ones(n_samples), var1]).T, hasconst=False).fit()
    intercept, slope = res.params

    return intercept, slope


def get_modelling_elements(
    target: pd.Series, features: pd.DataFrame, drop_features=None
):

    target = target.copy()
    features = features.copy()

    ones = pd.DataFrame({"one": [1]})
    target_as_series = TimeSeries.from_series(
        pd_series=target, freq="h", static_covariates=ones
    )

    global_columns = [cn for cn in features.columns if "local" not in cn]
    features_df = features[global_columns]
    if drop_features:
        features_df = features_df.drop(columns=drop_features)

    covariates = TimeSeries.from_series(pd_series=features_df, freq="h")

    target_scaler = Scaler()
    covariate_scaler = Scaler()

    target_scaler.fit(target_as_series)
    covariate_scaler.fit(covariates)

    train_test_cutoff = 0.8
    train_val_cutoff = 0.8

    train, test = target_as_series.split_after(train_test_cutoff)
    train, validation = train.split_after(train_val_cutoff)

    train_test_validation = (train, test, validation)
    scalers = (target_scaler, covariate_scaler)

    return train_test_validation, scalers, covariates


def get_index_tuples_for_training(
    series: TimeSeries, n_folds: int = 5, val_size: float = 0.2
) -> List[Tuple[TimeSeries]]:
    """Given a series, it returns a list of n_folds tuples. Each tuple contains two consecutive
    datetimeindex series, which are extracted from the time index of the input series.


    Parameters
    ----------
    series : TimeSeries
        Series to be used to train a model.
    n_folds : int, optional
        Number of splits for training, by default 5
    val_size : float, optional
        Proportion of validation size in each fold, by default 0.2

    Returns
    -------
    List[Tuple[TimeSeries]]
        _description_
    """

    def get_all_combinations(lst: List[int]) -> List[Tuple[int]]:

        def values_are_consecutive(iterator_):
            return all([b - a == 1 for a, b in zip(iterator_[:-1], iterator_[1:])])

        lst.sort()

        all_combinations = []
        for r in range(1, len(lst) + 1):
            # Generate combinations of length r and add them to the all_combinations list
            all_combinations.extend(combinations(lst, r))

        consecutive_combinations = [
            c for c in all_combinations if values_are_consecutive(c)
        ]
        return consecutive_combinations

    def filter_combinations(all_combinations: List[Tuple[int]]) -> List[Tuple[int]]:
        """Returns a list of tuples with the combinations of elements where each element appears the same number of times.

        Parameters
        ----------
        all_combinations : List[Tuple]
            _description_

        Returns
        -------
        List[Tuple]
            _description_
        """

        lengths = sorted({len(tup) for tup in all_combinations})

        filtered_combinations = []
        for length in lengths:
            combinations_of_length = [
                comb for comb in all_combinations if len(comb) == length
            ]
            unique_elements = {num for comb in combinations_of_length for num in comb}
            element_count = {num: 0 for num in unique_elements}

            filtered_combinations_of_length = []
            for comb in combinations_of_length:
                # Check if all elements in the combination are not used and if the element is in the combination
                if all(element_count[element] == 0 for element in comb):
                    filtered_combinations_of_length.append(comb)
                    # Increment the count for each element in the combination
                    for element in comb:
                        element_count[element] += 1
            filtered_combinations.extend(filtered_combinations_of_length)

        # Remove duplicates and sort the final list of filtered combinations
        filtered_combinations = sorted(
            set(filtered_combinations), key=lambda x: (len(x), x)
        )

        return filtered_combinations

    all_combinations = get_all_combinations(list(range(n_folds)))
    filtered_combinations = filter_combinations(all_combinations)

    time_index = series.time_index

    len_series = len(time_index)
    chunk_size = len_series // n_folds

    train_test_tuples = []
    for fold in filtered_combinations:
        i = fold[0]
        if len(fold) > 1:
            j = fold[-1]
        else:
            j = i + 1
        slice_i = slice(i * chunk_size, j * chunk_size)
        train_test_tuples.append(train_test_split(time_index[slice_i], val_size))

    return train_test_tuples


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

