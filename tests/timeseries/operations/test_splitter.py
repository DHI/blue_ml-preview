import pytest

from blue_ml.timeseries.operations import train_test_split, train_val_test_split
import numpy as np

def test_train_val_test_split_preserves_values(timeseries_of_integers):
    ts_train, ts_val, ts_test = train_val_test_split(
        timeseries_of_integers, train_size=0.5, val_size=0.25, test_size=0.25
    )


    combined_values = np.concatenate([ts_train.values, ts_val.values, ts_test.values])
    original_values = timeseries_of_integers.values

    assert len(combined_values) == len(original_values)
    assert (combined_values == original_values).all()


def test_train_val_test_split_three_way(timeseries_of_integers):
    ts_train, ts_val, ts_test = train_val_test_split(
        timeseries_of_integers, train_size=0.5, val_size=0.25, test_size=0.25
    )

    assert len(ts_train.time) == 3
    assert len(ts_val.time) == 1
    assert len(ts_test.time) == 2

    # preserves temporal order
    assert ts_train.time.values[-1] < ts_val.time.values[0]
    assert ts_val.time.values[-1] < ts_test.time.values[0]


def test_train_val_test_split_no_val_returns_two(timeseries_of_integers):
    ts_train, ts_test = train_val_test_split(timeseries_of_integers, train_size=0.5, val_size=None)

    assert len(ts_train.time) == 3
    assert len(ts_test.time) == 3

    # wrapper should behave the same
    ts_train_2, ts_test_2 = train_test_split(timeseries_of_integers, train_size=0.5)

    assert (ts_train.time.values == ts_train_2.time.values).all()
    assert (ts_test.time.values == ts_test_2.time.values).all()


def test_train_val_test_split_no_val_rejects_non_positive_test_size(timeseries_of_integers):
    with pytest.raises(ValueError):
        train_val_test_split(timeseries_of_integers, train_size=1.0, val_size=None)
