from typing import Iterable
from numpy import ndarray
from sklearn.pipeline import Pipeline
from .._timeseries import Timeseries, _TimeseriesView
import pandas as pd


class BluePipeline(Pipeline):

    _name_mapping = {
        "features": [],
        "labels": [],
    }

    """Pipeline of transforms with a final estimator, wrapping the scikit-learn
    :class:`sklearn.pipeline.Pipeline` class.
    Unique features of the :class:`BluePipeline` class include:
    - Timeseries-aware transformations: The pipeline can handle Timeseries objects"""

    def __init__(self, steps, *, memory=None, verbose=False):
        """Pipeline of transforms with a final estimator, wrapping the scikit-learn
        :class:`sklearn.pipeline.Pipeline` class.
        Unique features of the :class:`BluePipeline` class include:
        - Timeseries-aware transformations: The pipeline can handle Timeseries objects

        Parameters
        ----------
        steps :  list of tuples
            List of (name of step, estimator) tuples that are to be chained in
            sequential order. To be compatible with the scikit-learn API, all steps
            must define `fit`. All non-last steps must also define `transform`. See
            :ref:`Combining Estimators <combining_estimators>` for more details.
        memory : str or object with the joblib.Memory interface, default=None
            Used to cache the fitted transformers of the pipeline.
        verbose : bool, default=False
            If True, the time elapsed while fitting each step will be printed as it
            is completed.
        """
        super().__init__(steps, memory=memory, verbose=verbose)
        # Makes I/O consistent with BlueML
        self.set_output(transform="pandas")

    @staticmethod
    def _as_df(data):
        """Converts a Timeseries object to a DataFrame"""
        if isinstance(data, Timeseries):
            # Ts has .X, Y headers in columns
            data = data.to_dataframe().droplevel(0, axis=1)
        if isinstance(data, _TimeseriesView):
            # View doesnt have extra headers
            data = data.to_dataframe()
        return data

    @staticmethod
    def _as_ts(data):
        """Converts a DataFrame object to Timeseries"""
        if isinstance(data, Timeseries):
            # Ts has .X, Y headers in columns
            data = data.to_dataframe().droplevel(0, axis=1)
        if isinstance(data, _TimeseriesView):
            # View doesnt have extra headers
            data = data.to_dataframe()
        return data

    def fit(self, X, y=None, **params):

        X = BluePipeline._as_df(X)
        super().fit(X, y, **params)
        return self

    def transform(self, X):
        X = BluePipeline._as_df(X)
        return super().transform(X)

    def fit_transform(self, X: Iterable, y: Iterable | pd.Series | None | ndarray = None, **fit_params) -> ndarray:
        X = BluePipeline._as_df(X)
        return super().fit_transform(X, y, **fit_params)

    def inverse_transform(self, X, ignore_errors=False):
        X = BluePipeline._as_df(X)
        Xt = super().inverse_transform(X)

        # Attempt to restructure to Dataframe
        Xt = pd.DataFrame(Xt)
        try:
            cols = self.feature_names_in_
            Xt.columns = cols
        except:  # noqa: E722
            if not ignore_errors:
                raise ValueError("Could not estimate inverse column names")
        try:
            index = X.index
            Xt.index = index
        except:  # noqa: E722
            if not ignore_errors:
                raise ValueError("Could not estimate incerse column names")
        return Xt
