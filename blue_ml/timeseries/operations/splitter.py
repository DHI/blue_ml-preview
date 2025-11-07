"""Timeseries splitting utilities for train/validation/test sets."""

from typing import Optional, Tuple

from blue_ml.timeseries.timeseries import Timeseries


def train_val_test_split(
    ts: Timeseries,
    train_size: float = 0.7,
    val_size: float = 0.2,
    test_size: Optional[float] = None,
    shuffle: bool = False,
) -> Tuple[Timeseries, Timeseries, Timeseries]:
    """
    Split timeseries into train, validation, and test sets.

    Parameters
    ----------
    ts : Timeseries
        The timeseries to split
    train_size : float, default=0.7
        Proportion of data for training (0.0 to 1.0)
    val_size : float, default=0.2
        Proportion of data for validation (0.0 to 1.0)
    test_size : float, optional
        Proportion of data for testing. If None, uses remainder after train and val.
    shuffle : bool, default=False
        Whether to shuffle data before splitting (not recommended for time series)

    Returns
    -------
    ts_train : Timeseries
        Training set
    ts_val : Timeseries
        Validation set
    ts_test : Timeseries
        Test set

    Raises
    ------
    ValueError
        If split proportions don't sum to 1.0 or are not positive

    Examples
    --------
    >>> from blue_ml.timeseries.operations import train_val_test_split
    >>> ts_train, ts_val, ts_test = train_val_test_split(ts)
    >>> ts_train, ts_val, ts_test = train_val_test_split(ts, train_size=0.6, val_size=0.3)

    Notes
    -----
    For time series data, shuffle=False (default) preserves temporal order.
    The splits are made sequentially: train | validation | test
    """
    # Validate proportions
    if test_size is None:
        test_size = 1.0 - train_size - val_size

    total = train_size + val_size + test_size
    if not (0.99 <= total <= 1.01):  # Allow small floating point errors
        raise ValueError(
            f"Split proportions must sum to 1.0, got {total:.3f} "
            f"(train={train_size}, val={val_size}, test={test_size})"
        )

    if any(size <= 0 for size in [train_size, val_size, test_size]):
        raise ValueError("All split sizes must be positive")

    # Calculate split indices
    n_time = len(ts.time)
    train_end = int(n_time * train_size)
    val_end = int(n_time * (train_size + val_size))

    if shuffle:
        # TODO: Implement shuffled splitting if needed
        raise NotImplementedError("Shuffled splitting not yet implemented")

    # Sequential split (preserves temporal order)
    ts_train = ts.isel(time=slice(0, train_end))
    ts_val = ts.isel(time=slice(train_end, val_end))
    ts_test = ts.isel(time=slice(val_end, None))

    return ts_train, ts_val, ts_test


def train_test_split(
    ts: Timeseries,
    train_size: float = 0.8,
    test_size: Optional[float] = None,
    shuffle: bool = False,
) -> Tuple[Timeseries, Timeseries]:
    """
    Split timeseries into train and test sets.

    Parameters
    ----------
    ts : Timeseries
        The timeseries to split
    train_size : float, default=0.8
        Proportion of data for training (0.0 to 1.0)
    test_size : float, optional
        Proportion of data for testing. If None, uses remainder after train.
    shuffle : bool, default=False
        Whether to shuffle data before splitting

    Returns
    -------
    ts_train : Timeseries
        Training set
    ts_test : Timeseries
        Test set

    Raises
    ------
    ValueError
        If split proportions don't sum to 1.0 or are not positive

    Examples
    --------
    >>> from blue_ml.timeseries.operations import train_test_split
    >>> ts_train, ts_test = train_test_split(ts)
    >>> ts_train, ts_test = train_test_split(ts, train_size=0.7)

    Notes
    -----
    For time series data, shuffle=False (default) preserves temporal order.
    """
    if test_size is None:
        test_size = 1.0 - train_size

    total = train_size + test_size
    if not (0.99 <= total <= 1.01):
        raise ValueError(
            f"Split proportions must sum to 1.0, got {total:.3f} "
            f"(train={train_size}, test={test_size})"
        )

    if any(size <= 0 for size in [train_size, test_size]):
        raise ValueError("All split sizes must be positive")

    n_time = len(ts.time)
    train_end = int(n_time * train_size)

    if shuffle:
        raise NotImplementedError("Shuffled splitting not yet implemented")

    ts_train = ts.isel(time=slice(0, train_end))
    ts_test = ts.isel(time=slice(train_end, None))

    return ts_train, ts_test
