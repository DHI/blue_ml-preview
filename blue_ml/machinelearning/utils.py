import pandas as pd
import numpy as np

from itertools import combinations
from typing import List, Tuple, Union

import statsmodels.api as sm

from darts import TimeSeries
from darts.dataprocessing.transformers import Scaler
from darts.utils.model_selection import train_test_split

from statsmodels.tsa.stattools import ccf


def ccf_(x: Union[np.array, pd.Series], y: Union[np.array, pd.Series], nlags: int = 30):

    if isinstance(x, pd.Series):
        x = x.values

    if isinstance(y, pd.Series):
        y = y.values

    ccf_left = ccf(y, x, nlags=nlags)[::-1][:-1]
    ccf_right = ccf(x, y, nlags=nlags)
    ccf_values = np.concatenate([ccf_left, ccf_right])
    lag_axis = np.arange(-(nlags - 1), nlags)
    return pd.Series(ccf_values, index=lag_axis)


def get_lm_params(
    var1: pd.Series,
    var2: pd.Series,
) -> Tuple[float, float]:

    assert len(var1) == len(var2), "Series do not have equal length"

    n_samples = len(var1)

    res = sm.OLS(var2, np.array([np.ones(n_samples), var1]).T, hasconst=False).fit()
    intercept, slope = res.params

    return intercept, slope


def get_modelling_elements(target: pd.Series, features: pd.DataFrame, drop_features=None):

    target = target.copy()
    features = features.copy()

    ones = pd.DataFrame({"one": [1]})
    target_as_series = TimeSeries.from_series(pd_series=target, freq="h", static_covariates=ones)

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

        consecutive_combinations = [c for c in all_combinations if values_are_consecutive(c)]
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
            combinations_of_length = [comb for comb in all_combinations if len(comb) == length]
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
        filtered_combinations = sorted(set(filtered_combinations), key=lambda x: (len(x), x))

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
