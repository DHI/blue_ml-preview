import numpy as np
import pandas as pd

from typing import Union

from darts import TimeSeries
from sklearn.linear_model import LinearRegression

from blue_ml.machinelearning.utils import get_values
from blue_ml.machinelearning.architectures.regression.base_class import (
    BlueRegressionModel,
)


class BlueLinearModel(BlueRegressionModel):
    def __init__(self, **kwargs):
        self.model = LinearRegression(**kwargs)

    def fit(
        self,
        train: Union[np.array, pd.Series, TimeSeries],
        covariates: Union[np.array, pd.DataFrame, TimeSeries],
    ):

        y_ = get_values(train)
        X_ = get_values(covariates)

        idx_fit = np.where(~np.isnan(y_))[0]
        y_ = y_[idx_fit]
        X_ = X_[idx_fit]

        self.model.fit(X=X_, y=y_)

    def predict(
        self,
        covariates: Union[np.array, pd.DataFrame, TimeSeries],
    ):
        X_ = get_values(covariates)
        return self.model.predict(X_)
